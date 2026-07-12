"""Fast unit tests for the quantization wiring.

Like test_agent_tools.py, these import the package directly and load no model.
A real bitsandbytes load is CUDA-only (and would be far too slow for the suite),
so instead we test the three pure pieces of logic around it:

  * CLI args -> normalized descriptor      (config_from_args)
  * descriptor + device/dtype validation   (ModelConfig validators)
  * descriptor -> BitsAndBytesConfig        (model_runner.build_quantization_config)
  * --dtype "auto" -> concrete torch dtype  (ModelRunner._resolve_dtype)

The config/CLI tests use only inference_server.config (no torch). The last two
groups import model_runner (-> torch) lazily inside the test, so the rest still
run in an environment without torch installed. Constructing an 8-bit
BitsAndBytesConfig and all descriptor validation need no GPU and no bitsandbytes;
the 4-bit constructor, however, checks the installed bitsandbytes version in its
post_init, so the two 4-bit translation tests importorskip on bitsandbytes and
skip on dev boxes without it (they run on the GPU hosts that have it).
"""

from __future__ import annotations

import pytest

from inference_server.config import (
    ModelConfig,
    build_arg_parser,
    config_from_args,
)


# ---------------------------------------------------------------------------
# CLI -> descriptor
# ---------------------------------------------------------------------------


def _cfg(*extra: str) -> ModelConfig:
    """Parse a minimal CLI (cuda device so quantization validates) plus extras."""
    parser = build_arg_parser()
    args = parser.parse_args(
        ["--model-id", "some/model", "--device", "cuda", *extra]
    )
    return config_from_args(args)


def test_cli_defaults_quantization_to_none():
    assert _cfg().quantization is None


def test_cli_4bit_defaults():
    assert _cfg("--quantization", "4bit").quantization == {
        "mode": "4bit",
        "quant_type": "nf4",
        "double_quant": True,
    }


def test_cli_4bit_overrides():
    cfg = _cfg(
        "--quantization", "4bit",
        "--quant-4bit-type", "fp4",
        "--no-double-quant",
    )
    assert cfg.quantization == {
        "mode": "4bit",
        "quant_type": "fp4",
        "double_quant": False,
    }


def test_cli_8bit_ignores_4bit_subflags():
    # 8-bit mode carries no 4-bit knobs even if they were left at defaults.
    assert _cfg("--quantization", "8bit").quantization == {"mode": "8bit"}


# ---------------------------------------------------------------------------
# Placement (--device-map): CLI, validation, and the pure build_placement logic
# ---------------------------------------------------------------------------


def test_cli_defaults_device_map_to_single():
    assert _cfg().device_map == "single"


def test_cli_parses_device_map_auto():
    assert _cfg("--device-map", "auto").device_map == "auto"


def test_device_map_auto_accepted_on_cuda():
    cfg = ModelConfig(model_id="some/model", device="cuda", device_map="auto")
    assert cfg.device_map == "auto"


def test_device_map_auto_rejected_on_cpu():
    with pytest.raises(ValueError, match="requires --device cuda"):
        ModelConfig(model_id="some/model", device="cpu", device_map="auto")


def test_device_map_single_is_fine_on_cpu():
    # The default placement must not drag in the cuda requirement.
    cfg = ModelConfig(model_id="some/model", device="cpu")
    assert cfg.device_map == "single"


def test_build_placement_auto_shards_and_skips_manual_to():
    from inference_server.model_runner import build_placement

    # "auto" -> device_map="auto", accelerate owns placement (no manual .to()),
    # regardless of whether the model is quantized.
    assert build_placement("auto", "cuda", quantized=False) == ("auto", False)
    assert build_placement("auto", "cuda", quantized=True) == ("auto", False)


def test_build_placement_single_quantized_pins_to_device():
    from inference_server.model_runner import build_placement

    # bitsandbytes places the weights via device_map={"": device}; no .to().
    assert build_placement("single", "cuda", quantized=True) == ({"": "cuda"}, False)


def test_build_placement_single_unquantized_needs_manual_to():
    from inference_server.model_runner import build_placement

    # No device_map; load() moves the constructed model with .to(device).
    assert build_placement("single", "cuda", quantized=False) == (None, True)


# ---------------------------------------------------------------------------
# Validation (device / dtype / descriptor shape)
# ---------------------------------------------------------------------------


def test_valid_quantization_accepted():
    cfg = ModelConfig(
        model_id="some/model",
        device="cuda",
        dtype="auto",
        quantization={"mode": "4bit", "quant_type": "nf4", "double_quant": True},
    )
    assert cfg.quantization["mode"] == "4bit"


def test_quantization_rejected_on_cpu():
    with pytest.raises(ValueError, match="GPU-only"):
        ModelConfig(
            model_id="some/model",
            device="cpu",
            quantization={"mode": "8bit"},
        )


def test_quantization_rejected_with_float32():
    with pytest.raises(ValueError, match="float32"):
        ModelConfig(
            model_id="some/model",
            device="cuda",
            dtype="float32",
            quantization={"mode": "8bit"},
        )


def test_quantization_rejects_unknown_mode():
    with pytest.raises(ValueError, match="mode"):
        ModelConfig(
            model_id="some/model",
            device="cuda",
            quantization={"mode": "2bit"},
        )


def test_quantization_rejects_unknown_4bit_type():
    with pytest.raises(ValueError, match="quant_type"):
        ModelConfig(
            model_id="some/model",
            device="cuda",
            quantization={"mode": "4bit", "quant_type": "int4"},
        )


def test_no_quantization_needs_no_gpu():
    # The validator must not fire when quantization is absent: CPU/float32 stay
    # valid for a plain (unquantized) server.
    cfg = ModelConfig(model_id="some/model", device="cpu", dtype="float32")
    assert cfg.quantization is None


# ---------------------------------------------------------------------------
# descriptor -> BitsAndBytesConfig  (imports model_runner -> torch; done lazily)
# ---------------------------------------------------------------------------


def test_build_quantization_config_none_is_none():
    from inference_server.model_runner import build_quantization_config

    assert build_quantization_config(None, None) is None


def test_build_quantization_config_8bit():
    import torch

    from inference_server.model_runner import build_quantization_config

    bnb = build_quantization_config({"mode": "8bit"}, torch.float16)
    assert bnb.load_in_8bit is True
    assert bnb.load_in_4bit is False


def test_build_quantization_config_4bit_carries_compute_dtype_and_knobs():
    pytest.importorskip("bitsandbytes")  # 4-bit post_init checks its version
    import torch

    from inference_server.model_runner import build_quantization_config

    bnb = build_quantization_config(
        {"mode": "4bit", "quant_type": "nf4", "double_quant": True},
        torch.bfloat16,
    )
    assert bnb.load_in_4bit is True
    assert bnb.bnb_4bit_quant_type == "nf4"
    assert bnb.bnb_4bit_use_double_quant is True
    # The resolved --dtype flows through as the 4-bit compute dtype.
    assert bnb.bnb_4bit_compute_dtype == torch.bfloat16


def test_build_quantization_config_4bit_fp4_no_double_quant():
    pytest.importorskip("bitsandbytes")  # 4-bit post_init checks its version
    import torch

    from inference_server.model_runner import build_quantization_config

    bnb = build_quantization_config(
        {"mode": "4bit", "quant_type": "fp4", "double_quant": False},
        torch.float16,
    )
    assert bnb.bnb_4bit_quant_type == "fp4"
    assert bnb.bnb_4bit_use_double_quant is False


# ---------------------------------------------------------------------------
# --dtype "auto" resolution (imports model_runner -> torch; done lazily)
# ---------------------------------------------------------------------------


def _runner(device: str, dtype: str):
    from inference_server.model_runner import ModelRunner

    return ModelRunner(ModelConfig(model_id="some/model", device=device, dtype=dtype))


def test_resolve_dtype_explicit_passes_through():
    import torch

    assert _runner("cuda", "bfloat16")._resolve_dtype() is torch.bfloat16
    assert _runner("cpu", "float32")._resolve_dtype() is torch.float32


def test_resolve_dtype_auto_on_cpu_is_float32():
    import torch

    assert _runner("cpu", "auto")._resolve_dtype() is torch.float32


class _FakeProps:
    """Minimal stand-in for torch.cuda.get_device_properties(): only the
    compute-capability major version matters to _resolve_dtype."""

    def __init__(self, major: int) -> None:
        self.major = major


def test_resolve_dtype_auto_on_ampere_gpu_is_bfloat16(monkeypatch):
    import torch

    # Ampere+ (major >= 8) has native bf16.
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda idx: _FakeProps(8))
    assert _runner("cuda", "auto")._resolve_dtype() is torch.bfloat16


def test_resolve_dtype_auto_on_turing_gpu_is_float16(monkeypatch):
    import torch

    # Turing (T4, major 7) reports emulated bf16 via is_bf16_supported() but has
    # no native bf16, so "auto" must pick fp16 there — gate on the major version.
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda idx: _FakeProps(7))
    assert _runner("cuda", "auto")._resolve_dtype() is torch.float16
