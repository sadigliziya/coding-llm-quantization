"""Startup config. Fixed for the process lifetime, built once from CLI args."""

from __future__ import annotations

import argparse
import re
from typing import List, Literal, Optional

from pydantic import BaseModel, Field, field_validator, model_validator

from .agent_tools import available_tool_names

# dtypes -> torch dtypes at load time (model_runner.py). "auto" is resolved
# against the actual hardware in ModelRunner._resolve_dtype.
DType = Literal["auto", "float16", "bfloat16", "float32"]
Device = Literal["cuda", "cpu"]
DeviceMap = Literal["single", "auto"]

# Agent-loop defaults, kept next to the rest of the startup config.
# The tool-call pattern's one capture group is the JSON payload; the default
# is Qwen's <tool_call>{...}</tool_call>. Override via --tool-call-pattern.
DEFAULT_MAX_TOOL_ITERATIONS = 5
DEFAULT_TOOL_CALL_PATTERN = r"<tool_call>\s*(.*?)\s*</tool_call>"

# Selects the parser in model_runner.py. Re-serialization back into messages
# always goes through the model's own chat template, so it's format-agnostic.
#   "hermes"      - one JSON object per call, pulled out by --tool-call-pattern
#                   (Hermes / Qwen2.5-Instruct / Qwen3, and Qwen2.5-Coder with
#                   a pattern override).
#   "qwen3_coder" - Qwen3-Coder XML tags. Not JSON, needs its own parser;
#                   --tool-call-pattern is ignored.
TOOL_FORMATS = ("hermes", "qwen3_coder")
DEFAULT_TOOL_FORMAT = "hermes"
ToolFormat = Literal["hermes", "qwen3_coder"]

# Pre-quantized GPTQ loading. We don't quantize at load time - we load weights
# that are already GPTQ-quantized (the Kaggle *-gptq-int4/int8 inputs) and point
# GPTQConfig at the right backend. Bit-width is sniffed from the path in
# detect_quantization: int4 -> exllama_v2, int8 -> triton, neither -> full precision.
GPTQ_INT4_BACKEND = "exllama_v2"
GPTQ_INT8_BACKEND = "triton"


class ModelConfig(BaseModel):
    """Fixed, per-process model configuration."""

    model_id: str = Field(
        description="Hugging Face model identifier, e.g. 'Qwen/Qwen2.5-Coder-7B-Instruct'."
    )
    dtype: DType = "auto"
    device: Device = "cuda"
    # single = pin to `device`, auto = shard over visible GPUs (accelerate)
    device_map: DeviceMap = "single"
    tools: List[str] = Field(default_factory=list)

    max_tool_iterations: int = Field(
        default=DEFAULT_MAX_TOOL_ITERATIONS,
        ge=1,
        description="Max tool-using rounds before a final tool-free answer is forced.",
    )
    tool_call_pattern: str = Field(
        default=DEFAULT_TOOL_CALL_PATTERN,
        description=(
            "Regex whose single capture group is the JSON payload of a tool "
            "call in the model's output. Default matches Qwen. "
            "<tool_call>{...}</tool_call>. Only used by the 'hermes' tool format."
        ),
    )
    tool_format: ToolFormat = Field(
        default=DEFAULT_TOOL_FORMAT,
        description=(
            "How the model encodes tool calls: 'hermes' (JSON, extracted by "
            "tool_call_pattern) or 'qwen3_coder' (Qwen3-Coder's XML tags)."
        ),
    )

    # GPTQ descriptor like {"bits": 4, "backend": "exllama_v2"}, or None for full
    # precision. Not a CLI input - the validator below detects it from model_id,
    # so anything passed in here gets overwritten.
    quantization: Optional[dict] = None

    @field_validator("tools")
    @classmethod
    def _tools_are_known(cls, value: List[str]) -> List[str]:
        """Reject unknown tool names at construction so a typo fails fast."""
        known = set(available_tool_names())
        unknown = [name for name in value if name not in known]
        if unknown:
            raise ValueError(
                f"unknown tool(s): {', '.join(unknown)}. "
                f"available: {', '.join(sorted(known))}"
            )
        return value

    @field_validator("tool_call_pattern")
    @classmethod
    def _pattern_compiles_with_a_group(cls, value: str) -> str:
        """Reject a pattern that won't compile or has no capture group.

        The parser reads group(1) for the tool-call JSON, so catch a bad pattern
        at startup instead of at generation time.
        """
        try:
            compiled = re.compile(value, re.DOTALL)
        except re.error as exc:
            raise ValueError(f"tool_call_pattern is not a valid regex: {exc}")
        if compiled.groups < 1:
            raise ValueError(
                "tool_call_pattern must have exactly one capture group for the "
                "tool-call JSON payload"
            )
        return value

    @model_validator(mode="after")
    def _detect_and_validate_quantization(self) -> "ModelConfig":
        """Detect the GPTQ descriptor from model_id, then sanity-check device/dtype.

        The GPTQ exllama_v2/triton kernels are GPU-only and compute in fp16/bf16,
        so a detected quantization is incompatible with cpu / float32.
        """
        self.quantization = detect_quantization(self.model_id)
        if self.quantization is None:
            return self

        if self.device != "cuda":
            raise ValueError(
                "detected a GPTQ-quantized model path but --device is not cuda; "
                "the GPTQ exllama_v2/triton kernels require a GPU."
            )
        if self.dtype == "float32":
            raise ValueError(
                "a GPTQ-quantized model is incompatible with --dtype float32; use "
                "auto, float16, or bfloat16 (the GPTQ kernels compute in fp16/bf16)."
            )
        return self

    @model_validator(mode="after")
    def _validate_device_map(self) -> "ModelConfig":
        # 'auto' shards across GPUs - nothing to shard on CPU, so reject the combo.
        if self.device_map == "auto" and self.device != "cuda":
            raise ValueError(
                "--device-map auto requires --device cuda; it shards the model "
                "across the visible GPUs."
            )
        return self


def build_arg_parser() -> argparse.ArgumentParser:
    """Command-line interface for launching the server."""
    parser = argparse.ArgumentParser(
        description="Run the coding-agent evaluation inference server."
    )
    # Model configuration (fixed for the server's lifetime).
    parser.add_argument(
        "--model-id",
        required=True,
        help="Hugging Face model identifier, e.g. 'Qwen/Qwen2.5-Coder-7B-Instruct'.",
    )
    parser.add_argument(
        "--dtype",
        default="auto",
        choices=["auto", "float16", "bfloat16", "float32"],
        help=(
            "Model weight dtype (default: auto). 'auto' picks bf16 on GPUs that "
            "support it natively, fp16 on older GPUs (T4/P100), fp32 on CPU."
        ),
    )
    parser.add_argument(
        "--device",
        default="cuda",
        choices=["cuda", "cpu"],
        help="Device to load the model on (default: cuda).",
    )
    parser.add_argument(
        "--device-map",
        default="auto",
        choices=["single", "auto"],
        help=(
            "Model placement (default: single). 'single' keeps the whole model "
            "on --device. 'auto' shards it across all visible GPUs via "
            "accelerate — use it to run a model too big for one card, e.g. a "
            "4-bit 32B on 2xT4. Requires --device cuda."
        ),
    )
    # Agent tools. `choices` shows the valid set in --help and rejects typos.
    parser.add_argument(
        "--tools",
        nargs="*",
        default=[],
        choices=available_tool_names(),
        metavar="TOOL",
        help=(
            "Agent tools to expose to the model (space-separated). Omit for "
            "plain single-turn generation. Available: "
            f"{', '.join(available_tool_names())}."
        ),
    )
    parser.add_argument(
        "--max-tool-iterations",
        type=int,
        default=DEFAULT_MAX_TOOL_ITERATIONS,
        help=(
            "Max tool-using rounds before a final tool-free answer is forced "
            f"(default: {DEFAULT_MAX_TOOL_ITERATIONS}). Only relevant with --tools."
        ),
    )
    parser.add_argument(
        "--tool-call-pattern",
        default=DEFAULT_TOOL_CALL_PATTERN,
        help=(
            "Regex (one capture group = the tool-call JSON) matching how the "
            "model emits tool calls. Default matches Qwen/Hermes "
            "<tool_call>{...}</tool_call>. Override for models with other syntax."
        ),
    )
    parser.add_argument(
        "--tool-format",
        default=DEFAULT_TOOL_FORMAT,
        choices=list(TOOL_FORMATS),
        help=(
            "How the model encodes tool calls (default: "
            f"{DEFAULT_TOOL_FORMAT}). 'hermes' is a JSON object per call "
            "(extracted by --tool-call-pattern; fits Hermes/Qwen2.5-Instruct/"
            "Qwen3). 'qwen3_coder' parses Qwen3-Coder's <function=...> XML tags."
        ),
    )
    # Quantization has no flag - it's detected from --model-id at startup.

    # Dumping. On by default, one JSON record per /generate under <dump-dir>/<run_id>/.
    parser.add_argument(
        "--dump-dir",
        default=None,
        help=(
            "Directory to dump conversations and performance records into. Each "
            "server run gets its own <run_id> subdirectory. Defaults to "
            "inference_server/dumps. Ignored when --no-dump is given."
        ),
    )
    parser.add_argument(
        "--no-dump",
        action="store_true",
        help="Disable dumping of conversations and performance records.",
    )

    # HTTP server binding.
    parser.add_argument('--host', default='127.0.0.1', help='Bind host (default: 127.0.0.1).')
    parser.add_argument('--port', type=int, default=8000, help='Bind port (default: 8000).')
    return parser


def config_from_args(args: argparse.Namespace) -> ModelConfig:
    """Build the fixed ModelConfig from parsed CLI arguments."""
    return ModelConfig(
        model_id=args.model_id,
        dtype=args.dtype,
        device=args.device,
        device_map=args.device_map,
        tools=args.tools,
        max_tool_iterations=args.max_tool_iterations,
        tool_call_pattern=args.tool_call_pattern,
        tool_format=args.tool_format,
        # quantization is left to ModelConfig's validator, which detects it from
        # model_id; passing it here would just be overwritten.
    )


def detect_quantization(model_id: str) -> Optional[dict]:
    """GPTQ descriptor from the model path (int4/int8 marker), or None.

    e.g. ".../7b-instruct-gptq-int4/1" -> {"bits": 4, "backend": "exllama_v2"}.
    Neither marker means a full-precision checkpoint (None -> no GPTQConfig).
    Plain dict, no torch, so it stays importable without the ML stack.
    """
    lowerId = model_id.lower()
    if "int8" in lowerId:
        return {"bits": 8, "backend": GPTQ_INT8_BACKEND}
    if "int4" in lowerId:
        return {"bits": 4, "backend": GPTQ_INT4_BACKEND}
    return None
