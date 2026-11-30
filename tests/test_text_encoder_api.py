# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from unittest.mock import Mock, patch

from ardy.model.text_encoder_api import TEXT_ENCODER_HTTP_TIMEOUT_S, TextEncoderAPI


def test_client_uses_patient_http_timeout():
    with patch("ardy.model.text_encoder_api.Client") as client_cls:
        TextEncoderAPI("http://127.0.0.1:9550/")

    kwargs = client_cls.call_args.kwargs
    assert kwargs["verbose"] is False
    assert kwargs["httpx_kwargs"]["timeout"].timeout == TEXT_ENCODER_HTTP_TIMEOUT_S


def test_call_encodes_each_prompt_and_pads():
    encoder = TextEncoderAPI.__new__(TextEncoderAPI)
    encoder.client = Mock()
    encoder.client.predict.return_value = [{"value": "/tmp/emb.npy"}]
    encoder.device = "cpu"
    encoder.dtype = None

    with (
        patch("ardy.model.text_encoder_api.np.load") as load,
        patch("ardy.model.text_encoder_api.np.zeros") as zeros,
        patch("ardy.model.text_encoder_api.torch") as torch_mod,
    ):
        import numpy as np

        load.return_value = np.zeros((1, 4), dtype=np.float32)
        zeros.return_value = np.zeros((1, 1, 4), dtype=np.float32)
        torch_mod.from_numpy.return_value.to.return_value = "tensor"
        tensor, lengths = encoder.__call__(["a", "b"])

    assert encoder.client.predict.call_count == 2
    assert lengths == [1, 1]
    assert tensor == "tensor"
