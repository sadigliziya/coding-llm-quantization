"""Startup configuration for the inference server.

The values here are fixed for the lifetime of a server process. They are decided
once (from command-line arguments)

"""

from __future__ import annotations

import argparse
from typing import Literal, Optional

from pydantic import BaseModel, Field

# Supported dtypes, mapped to torch dtypes at load time in model_runner.py.
DType = Literal["float16", "bfloat16", "float32"]
Device = Literal["cuda", "cpu"]


class ModelConfig(BaseModel):
    """Fixed, per-process model configuration.
    """

    model_id: str = Field(
        description="Hugging Face model identifier, e.g. 'Qwen/Qwen2.5-Coder-7B-Instruct'."
    )
    dtype: DType = "float16"
    device: Device = "cuda"

    #NOTE: those should be later extended, not used right now
    quantization: Optional[dict] = None
    pruning: Optional[dict] = None
    kv_cache_eviction: Optional[dict] = None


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
        # Optimization settings are wired in here in future iterations.
    )
