"""Startup configuration for the inference server.

The values here are fixed for the lifetime of a server process. They are decided
once (from command-line arguments)

"""

from __future__ import annotations

import argparse
import re
from typing import List, Literal, Optional

from pydantic import BaseModel, Field, field_validator, model_validator

from .agent_tools import available_tool_names

# Supported dtypes, mapped to torch dtypes at load time in model_runner.py.
# "auto" defers the choice to load time, where the hardware is known: bf16 on
# GPUs that support it natively (Ampere+), fp16 on older GPUs (e.g. the T4/P100
# common on free Colab/Kaggle), fp32 on CPU. See ModelRunner._resolve_dtype.
DType = Literal["auto", "float16", "bfloat16", "float32"]
Device = Literal["cuda", "cpu"]
# Model placement across devices, decided at load time in model_runner.py.
# "single" keeps the whole model on the one --device (the original behaviour).
# "auto" hands placement to accelerate, which shards the layers across every
# visible GPU — the only way to run a model too big for one card, e.g. a 4-bit
# 32B across 2xT4 (16GB each). See ModelRunner.load / build_placement.
DeviceMap = Literal["single", "auto"]

# Agent-loop defaults. Kept here so they're visible
# alongside the rest of the startup config and easy to override per model.
#
# The tool-call pattern extracts the JSON payload of a tool call from the
# model's text output; its single capture group is that JSON. The default
# matches the <tool_call>{...}</tool_call> convention used by Qwen.
# Models with a different tool-call syntax override it via --tool-call-pattern.
DEFAULT_MAX_TOOL_ITERATIONS = 5
DEFAULT_TOOL_CALL_PATTERN = r"<tool_call>\s*(.*?)\s*</tool_call>"

# How the model encodes tool calls in its output text. This selects the *parser*
# in model_runner.py; the re-serialization back into messages is always the
# model's own chat template, so it is format-agnostic.
#
#   "hermes"      — a JSON object per call, extracted by --tool-call-pattern.
#                   Fits Hermes / Qwen2.5-Instruct / Qwen3 (default
#                   <tool_call>{json}</tool_call>) and, with a pattern override,
#                   Qwen2.5-Coder (<tools>{json}</tools>).
#   "qwen3_coder" — Qwen3-Coder's XML: <function=name><parameter=k>v</parameter>
#                   </function>. Not JSON, so it needs a dedicated parser rather
#                   than a regex; --tool-call-pattern is ignored for it.
TOOL_FORMATS = ("hermes", "qwen3_coder")
DEFAULT_TOOL_FORMAT = "hermes"
ToolFormat = Literal["hermes", "qwen3_coder"]

# GPTQ pre-quantized model loading. We do NOT quantize at load time anymore;
# instead we load models that are *already* GPTQ-quantized (e.g. the Kaggle
# `qwen2.5-coder/.../7b-instruct-gptq-int4` inputs) and just point transformers'
# GPTQConfig at the right kernel backend. Which backend depends on the bit-width,
# and the bit-width is auto-detected from the model path (see detect_quantization):
#
#   int4 -> 4-bit, exllama_v2 backend
#   int8 -> 8-bit, triton backend
#   (neither marker) -> full precision, no GPTQConfig
#
# The descriptor detect_quantization produces is a small dict, {"bits", "backend"},
# that model_runner turns into a transformers.GPTQConfig at load time.
GPTQ_INT4_BACKEND = "exllama_v2"
GPTQ_INT8_BACKEND = "triton"


class ModelConfig(BaseModel):
    """Fixed, per-process model configuration.
    """

    model_id: str = Field(
        description="Hugging Face model identifier, e.g. 'Qwen/Qwen2.5-Coder-7B-Instruct'."
    )
    dtype: DType = "auto"
    device: Device = "cuda"
    # "single" pins the model to `device`; "auto" shards it across all visible
    # GPUs via accelerate. See DeviceMap and build_placement.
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

    # GPTQ quantization descriptor, or None for full precision. Shape:
    #   {"bits": 4, "backend": "exllama_v2"}
    #   {"bits": 8, "backend": "triton"}
    # NOT a CLI input: it is auto-detected from model_id by the
    # _detect_and_validate_quantization validator below (the pre-quantized
    # Kaggle path encodes the bit-width, e.g. ".../7b-instruct-gptq-int4/1").
    # model_runner turns it into a transformers.GPTQConfig at load time. Any
    # value passed in explicitly is overwritten by the detected one.
    quantization: Optional[dict] = None

    #NOTE: those should be later extended, not used right now
    pruning: Optional[dict] = None
    kv_cache_eviction: Optional[dict] = None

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
        """Reject a pattern that won't compile or lacks a capture group.

        The parser reads ``match.group(1)`` for the tool-call JSON, so a pattern
        with no group would fail at generation time — catch it at startup.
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
        """Auto-detect the GPTQ descriptor from model_id and validate its context.

        Quantization is not a CLI switch: whether a model is GPTQ-quantized (and
        at what bit-width) is decided entirely by its path — the pre-quantized
        Kaggle inputs encode it as an 'int4'/'int8' marker. detect_quantization
        turns model_id into the descriptor (or None for a full-precision path);
        we then cross-check device/dtype, since the GPTQ exllama_v2/triton
        kernels are GPU-only and compute in fp16/bf16.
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
        """Reject 'auto' placement on CPU.

        'auto' means "shard across the visible GPUs"; there is nothing to shard
        on CPU, and pairing it with --device cpu is a configuration mistake we
        catch at startup rather than silently ignoring.
        """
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
    # Agent tools. Names must match entries in agent_tools.AVAILABLE_TOOLS;
    # `choices` surfaces the valid set in --help and rejects typos at parse time.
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
    # Quantization is NOT a CLI switch: it is auto-detected from --model-id at
    # startup (an 'int4'/'int8' marker in the pre-quantized Kaggle path selects
    # GPTQ 4-bit/exllama_v2 or 8-bit/triton; anything else loads full precision).
    # See detect_quantization / ModelConfig._detect_and_validate_quantization.

    # Conversation/performance dumping. On by default, writing one JSON record
    # per /generate call under <dump-dir>/<run_id>/ (see inference_server.dump).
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
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1).")
    parser.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000).")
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
    """Derive the GPTQ quantization descriptor from a model path, or None.

    The pre-quantized Kaggle inputs encode the bit-width in the path, e.g.
    ``.../qwen2.5-coder/transformers/7b-instruct-gptq-int4/1``. We key off the
    ``int4`` / ``int8`` marker and pick the matching kernel backend:

        int4 -> {"bits": 4, "backend": "exllama_v2"}
        int8 -> {"bits": 8, "backend": "triton"}

    A path with neither marker (a full-precision checkpoint) returns None, so the
    model loads without a GPTQConfig. The descriptor is a plain dict — no torch —
    so this stays importable without the ML stack; model_runner turns it into a
    transformers.GPTQConfig at load time.
    """
    lowered = model_id.lower()
    if "int8" in lowered:
        return {"bits": 8, "backend": GPTQ_INT8_BACKEND}
    if "int4" in lowered:
        return {"bits": 4, "backend": GPTQ_INT4_BACKEND}
    return None
