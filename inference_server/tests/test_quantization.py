"""Fast unit tests for the GPTQ quantization wiring.

Like test_agent_tools.py, these import the package directly and load no model.
A real GPTQ load is GPU-only (and would be far too slow for the suite), so
instead we test the pure pieces of logic around it:

  * model path -> normalized descriptor     (config.detect_quantization)
  * descriptor auto-population + validation  (ModelConfig validators)
  * descriptor -> GPTQConfig                 (model_runner.build_quantization_config)
  * placement decisions                      (model_runner.build_placement)
  * --dtype "auto" -> concrete torch dtype   (ModelRunner._resolve_dtype)

The detection/config tests use only inference_server.config (no torch). The
GPTQConfig-building and dtype tests import model_runner (-> torch) lazily inside
the test, so the rest still run without torch installed. Constructing a
GPTQConfig also needs a recent transformers with gptqmodel present, so those two
tests importorskip on gptqmodel and skip on dev boxes without it (they run on the
GPU hosts that have it).
"""

from __future__ import annotations

import pytest

from inference_server.config import (
    ModelConfig,
    build_arg_parser,
    config_from_args,
    detect_quantization,
)


# A representative Kaggle input path for each variant we run (qwen2.5-coder).
FP_PATH = "/kaggle/input/models/qwen-lm/qwen2.5-coder/transformers/7b-instruct/1"
INT4_PATH = "/kaggle/input/models/qwen-lm/qwen2.5-coder/transformers/7b-instruct-gptq-int4/1"
INT8_PATH = "/kaggle/input/models/qwen-lm/qwen2.5-coder/transformers/7b-instruct-gptq-int8/1"


# ---------------------------------------------------------------------------
# path -> descriptor  (detect_quantization)
# ---------------------------------------------------------------------------


def test_detect_full_precision_path_is_none():
    assert detect_quantization(FP_PATH) is None
    # A plain HF id with no marker is full precision too.
    assert detect_quantization("Qwen/Qwen2.5-Coder-7B-Instruct") is None


def test_detect_int4_path_is_exllama_v2():
    assert detect_quantization(INT4_PATH) == {"bits": 4, "backend": "exllama_v2"}


def test_detect_int8_path_is_triton():
    assert detect_quantization(INT8_PATH) == {"bits": 8, "backend": "triton"}


def test_detect_is_case_insensitive():
    assert detect_quantization("/some/Path/7B-Instruct-GPTQ-Int4/1") == {
        "bits": 4,
        "backend": "exllama_v2",
    }


# ---------------------------------------------------------------------------
# auto-population on ModelConfig (from CLI and directly)
# ---------------------------------------------------------------------------


def _cfg(model_id: str, *extra: str) -> ModelConfig:
    """Parse a minimal CLI (cuda device so a quantized path validates) plus extras."""
    parser = build_arg_parser()
    args = parser.parse_args(["--model-id", model_id, "--device", "cuda", *extra])
    return config_from_args(args)


def test_cli_full_precision_path_has_no_quantization():
    assert _cfg(FP_PATH).quantization is None


def test_cli_int4_path_populates_quantization():
    assert _cfg(INT4_PATH).quantization == {"bits": 4, "backend": "exllama_v2"}


def test_cli_int8_path_populates_quantization():
    assert _cfg(INT8_PATH).quantization == {"bits": 8, "backend": "triton"}


def test_explicitly_passed_quantization_is_overwritten_by_detection():
    # quantization is derived from model_id, never taken from the input value.
    cfg = ModelConfig(
        model_id=FP_PATH, device="cuda", quantization={"bits": 4, "backend": "x"}
    )
    assert cfg.quantization is None


# ---------------------------------------------------------------------------
# validation (device / dtype context of a detected quantized model)
# ---------------------------------------------------------------------------


def test_quantized_model_accepted_on_cuda():
    cfg = ModelConfig(model_id=INT4_PATH, device="cuda", dtype="auto")
    assert cfg.quantization == {"bits": 4, "backend": "exllama_v2"}


def test_quantized_model_rejected_on_cpu():
    with pytest.raises(ValueError, match="require a GPU"):
        ModelConfig(model_id=INT4_PATH, device="cpu")


def test_quantized_model_rejected_with_float32():
    with pytest.raises(ValueError, match="float32"):
        ModelConfig(model_id=INT8_PATH, device="cuda", dtype="float32")


def test_full_precision_needs_no_gpu():
    # No quantization detected -> CPU/float32 stay valid for a plain server.
    cfg = ModelConfig(model_id=FP_PATH, device="cpu", dtype="float32")
    assert cfg.quantization is None


# ---------------------------------------------------------------------------
# Placement (--device-map): CLI, validation, and the pure build_placement logic
# ---------------------------------------------------------------------------


def test_cli_defaults_device_map_to_auto():
    assert _cfg(FP_PATH).device_map == "auto"


def test_cli_parses_device_map_single():
    assert _cfg(FP_PATH, "--device-map", "single").device_map == "single"


def test_device_map_auto_accepted_on_cuda():
    cfg = ModelConfig(model_id=FP_PATH, device="cuda", device_map="auto")
    assert cfg.device_map == "auto"


def test_device_map_auto_rejected_on_cpu():
    with pytest.raises(ValueError, match="requires --device cuda"):
        ModelConfig(model_id=FP_PATH, device="cpu", device_map="auto")


def test_device_map_single_is_fine_on_cpu():
    cfg = ModelConfig(model_id=FP_PATH, device="cpu", device_map="single")
    assert cfg.device_map == "single"


def test_build_placement_auto_shards_and_skips_manual_to():
    from inference_server.model_runner import build_placement

    # "auto" -> device_map="auto", accelerate owns placement (no manual .to()),
    # regardless of whether the model is quantized.
    assert build_placement("auto", "cuda", quantized=False) == ("auto", False)
    assert build_placement("auto", "cuda", quantized=True) == ("auto", False)


def test_build_placement_single_quantized_pins_to_device():
    from inference_server.model_runner import build_placement

    # The GPTQ weights are placed via device_map={"": device}; no .to().
    assert build_placement("single", "cuda", quantized=True) == ({"": "cuda"}, False)


def test_build_placement_single_unquantized_needs_manual_to():
    from inference_server.model_runner import build_placement

    # No device_map; load() moves the constructed model with .to(device).
    assert build_placement("single", "cuda", quantized=False) == (None, True)


# ---------------------------------------------------------------------------
# descriptor -> GPTQConfig  (imports model_runner -> torch; done lazily)
# ---------------------------------------------------------------------------


def test_build_quantization_config_none_is_none():
    from inference_server.model_runner import build_quantization_config

    assert build_quantization_config(None) is None


def test_build_quantization_config_int4_is_exllama_v2():
    pytest.importorskip("gptqmodel")  # GPTQConfig(backend=...) needs the gptqmodel stack

    from inference_server.model_runner import build_quantization_config

    gptq = build_quantization_config({"bits": 4, "backend": "exllama_v2"})
    assert gptq.bits == 4
    assert gptq.backend == "exllama_v2"


def test_build_quantization_config_int8_is_triton():
    pytest.importorskip("gptqmodel")

    from inference_server.model_runner import build_quantization_config

    gptq = build_quantization_config({"bits": 8, "backend": "triton"})
    assert gptq.bits == 8
    assert gptq.backend == "triton"


# ---------------------------------------------------------------------------
# --dtype "auto" resolution (imports model_runner -> torch; done lazily)
# ---------------------------------------------------------------------------


def _runner(device: str, dtype: str):
    from inference_server.model_runner import ModelRunner

    return ModelRunner(ModelConfig(model_id=FP_PATH, device=device, dtype=dtype))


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
