"""Inference server package for the coding-agent evaluation study.

Loads a single Hugging Face model at startup and serves code generation over
HTTP behind a stable, model-agnostic request/response contract.
"""

from .config import ModelConfig
from .app import create_app

__all__ = ["ModelConfig", "create_app"]
