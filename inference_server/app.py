"""HTTP layer: FastAPI app with /health and /generate.

Responsibilities kept here:
  * load the model once, in the background, at startup;
  * validate requests (declaratively via Pydantic) and map failures to clear
    status codes (400 / 503 / 500);
  * never crash on a single bad request — the server stays up for the next call.
"""

from __future__ import annotations

import asyncio
import logging
import threading
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, status
from fastapi.concurrency import run_in_threadpool
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from .config import ModelConfig
from .dump import RunDumper
from .model_runner import ModelRunner
from .schemas import GenerateRequest, GenerateResponse, Message, Performance

logger = logging.getLogger(__name__)


def create_app(config: ModelConfig, dumper: RunDumper | None = None) -> FastAPI:
    """Build a FastAPI app bound to a fixed model configuration.

    When ``dumper`` is given, every successful /generate exchange (request,
    configuration, conversation, performance) is persisted to disk for offline
    analysis. When ``None``, dumping is disabled and behaviour is unchanged.
    """

    runner = ModelRunner(config)

    # One model on one GPU: generation is serialized so concurrent callers
    # (e.g. the accuracy and security evaluators hitting the same server) never
    # contend for the device. Contention would inflate the measured latency and
    # risk OOM — both fatal for a study whose output *is* the timing. Callers
    # queue on this lock and run one at a time. Assumes a single uvicorn worker
    # (one event loop); running multiple workers would need a cross-process
    # mechanism instead.
    #
    # The lock is created lazily on first use so it binds to the running event
    # loop, not whatever loop happened to exist when create_app was called
    # (which raises "attached to a different loop" on Python < 3.10).
    generation_lock: asyncio.Lock | None = None

    def get_generation_lock() -> asyncio.Lock:
        nonlocal generation_lock
        if generation_lock is None:
            generation_lock = asyncio.Lock()
        return generation_lock

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # Load the model in a background thread so the server accepts
        # connections immediately and /health can report "loading" until the
        # model is ready. The orchestrator polls /health to know when to start
        # sending requests.
        def _load() -> None:
            try:
                runner.load()
            except Exception:  # noqa: BLE001 - log and stay up; /health stays "loading"
                logger.exception("Model failed to load")

        thread = threading.Thread(target=_load, name="model-loader", daemon=True)
        thread.start()
        yield

    app = FastAPI(title="Inference Server", lifespan=lifespan)

    # ------------------------------------------------------------------
    # Error handling: turn validation failures into 400s with a clear,
    # machine-readable body and no stack traces. Every rejection is logged
    # server-side so failures during an unattended sweep are diagnosable.
    # ------------------------------------------------------------------
    @app.exception_handler(RequestValidationError)
    async def _validation_handler(request: Request, exc: RequestValidationError):
        detail = _format_validation_error(exc)
        logger.warning("Rejected request (400) to %s: %s", request.url.path, detail)
        return JSONResponse(
            status_code=status.HTTP_400_BAD_REQUEST,
            content={"error": "invalid_request", "detail": detail},
        )

    @app.get("/health")
    async def health():
        """Report readiness. The orchestrator polls this before sending work.

        max_tool_iterations lets a client verify its own repair/tool-call
        budget actually matches what this server was started with - without
        it, security_eval/agent/run_agent_experiment.py's --max-tool-iterations
        CLI flag could silently drift from CONFIG["max_repair_attempts"]
        (see security/improvement_tickets_phase20.md's I12)."""
        return {
            "status": "ready" if runner.is_ready else "loading",
            "model_loaded": runner.is_ready,
            "model_id": config.model_id,
            "max_tool_iterations": config.max_tool_iterations,
        }

    @app.post("/generate", response_model=GenerateResponse)
    async def generate(req: GenerateRequest):
        # 503 while the model is still loading — request never reaches the model.
        if not runner.is_ready:
            logger.warning("Rejected request (503) to /generate: model not ready")
            return JSONResponse(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                content={"error": "unavailable", "detail": "model is still loading"},
            )

        try:
            # Serialize generation: acquire the lock before starting so only one
            # request touches the model at a time. Queue-wait happens here,
            # outside runner.generate's timer, so it doesn't skew the metrics.
            # Generation itself is blocking (CPU/GPU bound), so it runs off the
            # event loop to keep /health responsive. The runner owns the
            # conversation (and, later, any agent loop that grows it).
            async with get_generation_lock():
                conversation, performance = await run_in_threadpool(
                    runner.generate,
                    req.prompt,
                    req.generation_params,
                    req.system_prompt,
                )
        except Exception:
            # Genuine server-side failure (e.g. CUDA OOM). Log full detail
            # server-side, return a generic 500, and stay alive.
            logger.exception("Generation failed")
            return JSONResponse(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                content={"error": "internal_error", "detail": "generation failed"},
            )

        response = GenerateResponse(
            configuration=config,
            conversation=[Message(**turn) for turn in conversation],
            performance=Performance(**performance),
        )

        # Persist the exchange for offline analysis. Best-effort: RunDumper.record
        # never raises, so a dump failure can't fail a request whose generation
        # already succeeded.
        if dumper is not None:
            dumper.record(
                request={
                    "prompt": req.prompt,
                    "system_prompt": req.system_prompt,
                    "generation_params": req.generation_params.model_dump(),
                },
                configuration=config.model_dump(),
                conversation=conversation,
                performance=performance,
            )

        return response

    return app


def _format_validation_error(exc: RequestValidationError) -> str:
    """Turn Pydantic's first error into a short 'field: reason' string."""
    errors = exc.errors()
    if not errors:
        return "invalid request body"
    first = errors[0]
    # loc is like ("body", "generation_params", "temperature"); drop the
    # leading "body" for a caller-friendly field path.
    loc = [str(p) for p in first.get("loc", []) if p != "body"]
    field = ".".join(loc) if loc else "request"
    return f"{field}: {first.get('msg', 'invalid value')}"
