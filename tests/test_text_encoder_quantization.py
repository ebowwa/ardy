# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import importlib
import sys
from unittest.mock import Mock, patch

import pytest

from ardy.model.llm2vec.llm2vec_wrapper import LLM2VecEncoder

load_model = importlib.import_module("ardy.model.load_model")


def test_native_loading_keeps_post_load_placement():
    encoder = Mock()
    encoder.to.return_value = encoder

    with (
        patch.object(load_model, "instantiate_from_dict", return_value=encoder) as instantiate,
        patch.object(load_model.torch.cuda, "is_available", return_value=False),
    ):
        result = load_model.load_text_encoder(mode="local", device="cpu")

    assert result is encoder
    instantiate.assert_called_once()
    assert "quantization" not in instantiate.call_args.args[0]
    encoder.to.assert_called_once_with(device="cpu", dtype=load_model.torch.bfloat16)


def test_int8_uses_loader_placement_without_post_load_cast():
    encoder = Mock()

    with (
        patch.object(load_model, "instantiate_from_dict", return_value=encoder) as instantiate,
        patch.object(load_model.torch.cuda, "is_available", return_value=True),
        patch.object(load_model.torch.cuda, "device_count", return_value=1),
    ):
        result = load_model.load_text_encoder(
            mode="local",
            device="cuda:0",
            quantization="int8",
        )

    assert result is encoder
    conf = instantiate.call_args.args[0]
    assert conf["quantization"] == "int8"
    assert conf["device"] == "cuda:0"
    encoder.to.assert_not_called()


@pytest.mark.parametrize("mode", ["auto", "api"])
def test_int8_rejects_non_local_modes(mode):
    with pytest.raises(ValueError, match="only with mode='local'"):
        load_model.load_text_encoder(mode=mode, quantization="int8", device="cuda")


def test_int8_rejects_cpu():
    with pytest.raises(ValueError, match="requires a CUDA device"):
        load_model.load_text_encoder(mode="local", quantization="int8", device="cpu")


def test_int8_rejects_missing_cuda():
    with (
        patch.object(load_model.torch.cuda, "is_available", return_value=False),
        pytest.raises(RuntimeError, match="CUDA is not available"),
    ):
        load_model.load_text_encoder(mode="local", quantization="int8", device="cuda")


def test_int8_rejects_fp32_and_invalid_cuda_index():
    with pytest.raises(ValueError, match="cannot be enabled together"):
        load_model.load_text_encoder(mode="local", quantization="int8", fp32=True, device="cuda")

    with (
        patch.object(load_model.torch.cuda, "is_available", return_value=True),
        patch.object(load_model.torch.cuda, "device_count", return_value=1),
        pytest.raises(ValueError, match="index 1 is unavailable"),
    ):
        load_model.load_text_encoder(mode="local", quantization="int8", device="cuda:1")


def test_llm2vec_int8_passes_bitsandbytes_config_and_device_map():
    loaded = Mock()
    loaded.parameters.return_value = []

    with (
        patch.dict(sys.modules, {"bitsandbytes": Mock()}),
        patch("transformers.BitsAndBytesConfig") as config_cls,
        patch(
            "ardy.model.llm2vec.llm2vec_wrapper.LLM2Vec.from_pretrained",
            return_value=loaded,
        ) as from_pretrained,
    ):
        encoder = LLM2VecEncoder(
            base_model_name_or_path="base",
            peft_model_name_or_path="adapter",
            dtype="bfloat16",
            llm_dim=4096,
            device="cuda:1",
            quantization="int8",
        )

    config_cls.assert_called_once_with(load_in_8bit=True)
    kwargs = from_pretrained.call_args.kwargs
    assert kwargs["quantization_config"] is config_cls.return_value
    assert kwargs["device_map"] == {"": "cuda:1"}
    loaded.to.assert_not_called()
    assert encoder._device == "cuda:1"

    assert encoder.to(device="cuda:1") is encoder
    with pytest.raises(ValueError, match="cannot be moved or cast"):
        encoder.to(dtype=load_model.torch.bfloat16)


def test_explicit_device_is_not_overridden_by_environment():
    loaded = Mock()
    loaded.parameters.return_value = []

    with (
        patch.dict("os.environ", {"TEXT_ENCODER_DEVICE": "cuda:0"}),
        patch.dict(sys.modules, {"bitsandbytes": Mock()}),
        patch("transformers.BitsAndBytesConfig"),
        patch("ardy.model.llm2vec.llm2vec_wrapper.LLM2Vec.from_pretrained", return_value=loaded) as loader,
    ):
        LLM2VecEncoder(
            base_model_name_or_path="base",
            peft_model_name_or_path="adapter",
            dtype="bfloat16",
            llm_dim=4096,
            device="cuda:1",
            quantization="int8",
        )

    assert loader.call_args.kwargs["device_map"] == {"": "cuda:1"}


def test_resolve_quantization_accepts_int8wo_int4wo_and_none_forms():
    assert load_model._resolve_text_encoder_quantization("int8wo") == "int8wo"
    assert load_model._resolve_text_encoder_quantization("int4wo") == "int4wo"
    assert load_model._resolve_text_encoder_quantization("NONE") is None
    assert load_model._resolve_text_encoder_quantization("native") is None
    with pytest.raises(ValueError, match="'int8', 'int8wo', 'int4wo' or 'none'"):
        load_model._resolve_text_encoder_quantization("int3")


def test_int8_rejects_cpu_with_int8wo_hint():
    with pytest.raises(ValueError, match="use 'int8wo'"):
        load_model._validate_int8_device("cpu", "int8")


def test_int8wo_rejects_unsupported_device_type():
    with pytest.raises(ValueError, match="supports mps, cpu and cuda"):
        load_model._validate_int8_device("xpu", "int8wo")


def test_int8wo_mps_requires_mps_available():
    with (
        patch.object(load_model.torch.backends.mps, "is_available", return_value=False),
        pytest.raises(RuntimeError, match="MPS is not available"),
    ):
        load_model._validate_int8_device("mps", "int8wo")


def test_int8wo_load_passes_device_for_wrapper_placement():
    encoder = Mock()

    with (
        patch.object(load_model, "instantiate_from_dict", return_value=encoder) as instantiate,
        patch.object(load_model.torch.backends.mps, "is_available", return_value=True),
    ):
        result = load_model.load_text_encoder(mode="local", device="mps", quantization="int8wo")

    assert result is encoder
    conf = instantiate.call_args.args[0]
    assert conf["quantization"] == "int8wo"
    assert conf["device"] == "mps"
    # torchao placement happens inside the wrapper right after loading.
    encoder.to.assert_not_called()


def test_llm2vec_int8wo_passes_torchao_config_and_moves_after_load():
    loaded = Mock()
    loaded.to.return_value = loaded
    loaded.parameters.return_value = []

    with (
        patch.dict(sys.modules, {"torchao": Mock()}),
        patch("torchao.quantization.Int8WeightOnlyConfig") as int8_cfg,
        patch("transformers.TorchAoConfig") as config_cls,
        patch(
            "ardy.model.llm2vec.llm2vec_wrapper.LLM2Vec.from_pretrained",
            return_value=loaded,
        ) as from_pretrained,
    ):
        encoder = LLM2VecEncoder(
            base_model_name_or_path="base",
            peft_model_name_or_path=None,
            dtype="bfloat16",
            llm_dim=4096,
            device="mps",
            quantization="int8wo",
        )

    config_cls.assert_called_once_with(int8_cfg.return_value)
    kwargs = from_pretrained.call_args.kwargs
    assert kwargs["quantization_config"] is config_cls.return_value
    loaded.to.assert_called_once_with("mps")
    assert encoder._device == "mps"
    assert encoder.to(device="mps") is encoder


def test_text_encoder_peft_none_drops_adapter_path():
    encoder = Mock()
    encoder.to.return_value = encoder

    with (
        patch.object(load_model, "instantiate_from_dict", return_value=encoder) as instantiate,
        patch.dict("os.environ", {"TEXT_ENCODER_PEFT": "none"}),
    ):
        load_model.load_text_encoder(mode="local", device="cpu")

    conf = instantiate.call_args.args[0]
    assert "peft_model_name_or_path" not in conf


def test_text_encoder_peft_override_sets_adapter_path():
    encoder = Mock()
    encoder.to.return_value = encoder

    with (
        patch.object(load_model, "instantiate_from_dict", return_value=encoder) as instantiate,
        patch.dict("os.environ", {"TEXT_ENCODER_PEFT": "custom/adapter"}),
    ):
        load_model.load_text_encoder(mode="local", device="cpu")

    conf = instantiate.call_args.args[0]
    assert conf["peft_model_name_or_path"] == "custom/adapter"
