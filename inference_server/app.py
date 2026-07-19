"""HTTP layer: FastAPI app with /health and /generate.

Loads the model once in the background at startup, validates requests via
Pydantic, and maps failures to 400/503/500. A bad request never takes the
server down.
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
    generation_lock: asyncio.Lock | None = None

    def get_generation_lock() -> asyncio.Lock:
        nonlocal generation_lock
        if generation_lock is None:
            generation_lock = asyncio.Lock()
        return generation_lock

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # Load in a background thread so we accept connections right away and
        # /health can report "loading" until the model is ready.
        def _load() -> None:
            try:
                runner.load()
            except Exception:  # noqa: BLE001 - log and stay up; /health stays "loading"
                logger.exception("Model failed to load")

        thread = threading.Thread(target=_load, name="model-loader", daemon=True)
        thread.start()
        yield

    app = FastAPI(title="Inference Server", lifespan=lifespan)

    # Validation failures -> 400 with a clean body, no stack traces. Log every
    # rejection so an unattended sweep stays diagnosable.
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
        """Readiness probe; the orchestrator polls this before sending work.

        We echo max_tool_iterations so a client can check its own repair budget
        matches what the server was launched with (drift bug, tickets I12).
        """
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
            # One request reaches the model at a time. The queue-wait sits here,
            # outside runner.generate's timer, so it doesn't skew the metrics.
            # generate() is blocking (CPU/GPU), so push it off the event loop.
            async with get_generation_lock():
                conversation, performance = await run_in_threadpool(
                    runner.generate,
                    req.prompt,
                    req.generation_params,
                    req.system_prompt,
                )
        except Exception:
            # Real server-side failure (e.g. CUDA OOM): log it, return a 500, stay up.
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

        # Best-effort persistence; record() never raises so a dump failure
        # can't sink an already-successful request.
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
    """Pydantic's first error as a short 'field: reason' string."""
    errors = exc.errors()
    if not errors:
        return "invalid request body"
    first = errors[0]
    loc = [str(p) for p in first.get("loc", []) if p != "body"]
    fieldName = ".".join(loc) if loc else "request"
    return f"{fieldName}: {first.get('msg', 'invalid value')}"
