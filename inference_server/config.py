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

# bitsandbytes quantization. The two supported bit-widths, and the 4-bit
# quant-type choices. These name the *descriptor* that config_from_args builds
# from the CLI and that model_runner translates into a BitsAndBytesConfig; the
# compute dtype is not named here — it is derived from the resolved --dtype at
# load time (see ModelRunner._resolve_dtype).
QUANT_MODES = ("4bit", "8bit")
QUANT_4BIT_TYPES = ("nf4", "fp4")
DEFAULT_QUANT_4BIT_TYPE = "nf4"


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

    # bitsandbytes quantization descriptor, or None for full precision. Shape:
    #   {"mode": "8bit"}
    #   {"mode": "4bit", "quant_type": "nf4"|"fp4", "double_quant": bool}
    # Normally built from the CLI by config_from_args; validated by
    # _validate_quantization below. model_runner turns it into a
    # BitsAndBytesConfig at load time.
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
    def _validate_quantization(self) -> "ModelConfig":
        """Validate the quantization descriptor and its device/dtype context.

        Runs after all fields are set so it can cross-check device and dtype.
        bitsandbytes is CUDA-only and its 4-bit path computes in fp16/bf16, so a
        CPU device or a float32 dtype is a configuration error we reject at
        startup rather than letting bnb fail cryptically mid-load.
        """
        q = self.quantization
        if q is None:
            return self

        mode = q.get("mode")
        if mode not in QUANT_MODES:
            raise ValueError(
                f"quantization.mode must be one of {QUANT_MODES}, got {mode!r}"
            )
        if mode == "4bit":
            quant_type = q.get("quant_type", DEFAULT_QUANT_4BIT_TYPE)
            if quant_type not in QUANT_4BIT_TYPES:
                raise ValueError(
                    f"quantization.quant_type must be one of {QUANT_4BIT_TYPES}, "
                    f"got {quant_type!r}"
                )
        if self.device != "cuda":
            raise ValueError(
                "quantization requires --device cuda; bitsandbytes is GPU-only."
            )
        if self.dtype == "float32":
            raise ValueError(
                "quantization is incompatible with --dtype float32; use auto, "
                "float16, or bfloat16 (float32 defeats the purpose and bnb "
                "computes in fp16/bf16)."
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
        default="single",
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
    # Quantization (bitsandbytes, GPU-only). Omit --quantization for full
    # precision. The 4-bit sub-flags only apply when --quantization 4bit.
    parser.add_argument(
        "--quantization",
        choices=list(QUANT_MODES),
        default=None,
        help=(
            "Enable bitsandbytes quantization at load time (requires --device "
            "cuda). Omit for full precision. '4bit' is the smallest footprint; "
            "'8bit' is higher quality but larger/slower."
        ),
    )
    parser.add_argument(
        "--quant-4bit-type",
        choices=list(QUANT_4BIT_TYPES),
        default=DEFAULT_QUANT_4BIT_TYPE,
        help=(
            f"4-bit quantization type (default: {DEFAULT_QUANT_4BIT_TYPE}). Only "
            "used with --quantization 4bit. nf4 is usually more accurate than fp4."
        ),
    )
    parser.add_argument(
        "--no-double-quant",
        dest="double_quant",
        action="store_false",
        help=(
            "Disable double quantization for 4-bit (on by default; it saves a "
            "little extra memory at negligible cost). Only used with "
            "--quantization 4bit."
        ),
    )
    parser.set_defaults(double_quant=True)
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
        quantization=_quantization_from_args(args),
    )


def _quantization_from_args(args: argparse.Namespace) -> Optional[dict]:
    """Assemble the normalized quantization descriptor from CLI args.

    None when --quantization was omitted. The 4-bit sub-flags are only folded in
    for the 4-bit mode; they are ignored (left at their defaults) for 8-bit.
    """
    if args.quantization is None:
        return None
    if args.quantization == "8bit":
        return {"mode": "8bit"}
    return {
        "mode": "4bit",
        "quant_type": args.quant_4bit_type,
        "double_quant": args.double_quant,
    }
