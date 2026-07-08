"""Startup configuration for the inference server.

The values here are fixed for the lifetime of a server process. They are decided
once (from command-line arguments)

"""

from __future__ import annotations

import argparse
import re
from typing import List, Literal, Optional

from pydantic import BaseModel, Field, field_validator

from .agent_tools import available_tool_names

# Supported dtypes, mapped to torch dtypes at load time in model_runner.py.
DType = Literal["float16", "bfloat16", "float32"]
Device = Literal["cuda", "cpu"]

# Agent-loop defaults. Kept here so they're visible
# alongside the rest of the startup config and easy to override per model.
#
# The tool-call pattern extracts the JSON payload of a tool call from the
# model's text output; its single capture group is that JSON. The default
# matches the <tool_call>{...}</tool_call> convention used by Qwen.
# Models with a different tool-call syntax override it via --tool-call-pattern.
DEFAULT_MAX_TOOL_ITERATIONS = 5
DEFAULT_TOOL_CALL_PATTERN = r"<tool_call>\s*(.*?)\s*</tool_call>"


class ModelConfig(BaseModel):
    """Fixed, per-process model configuration.
    """

    model_id: str = Field(
        description="Hugging Face model identifier, e.g. 'Qwen/Qwen2.5-Coder-7B-Instruct'."
    )
    dtype: DType = "float16"
    device: Device = "cuda"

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
            "<tool_call>{...}</tool_call>."
        ),
    )

    #NOTE: those should be later extended, not used right now
    quantization: Optional[dict] = None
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
        default="float16",
        choices=["float16", "bfloat16", "float32"],
        help="Model weight dtype (default: float16).",
    )
    parser.add_argument(
        "--device",
        default="cuda",
        choices=["cuda", "cpu"],
        help="Device to load the model on (default: cuda).",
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
        tools=args.tools,
        max_tool_iterations=args.max_tool_iterations,
        tool_call_pattern=args.tool_call_pattern,
        # Optimization settings are wired in here in future iterations.
    )
