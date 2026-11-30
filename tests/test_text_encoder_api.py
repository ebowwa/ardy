# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from unittest.mock import Mock, patch

from ardy.model.text_encoder_api import TEXT_ENCODER_HTTP_TIMEOUT_S, TextEncoderAPI


def test_client_uses_patient_http_timeout():
    with patch("ardy.model.text_encoder_api.Client") as client_cls:
        TextEncoderAPI("http://127.0.0.1:9550/")

    kwargs = client_cls.call_args.kwargs
    assert kwargs["verbose"] is False
    assert kwargs["httpx_kwargs"]["timeout"].read == TEXT_ENCODER_HTTP_TIMEOUT_S


def test_call_encodes_each_prompt_and_pads(tmp_path):
    import numpy as np

    encoder = TextEncoderAPI.__new__(TextEncoderAPI)
    encoder.client = Mock()
    encoder.device = "cpu"
    encoder.dtype = None

    paths = []
    for i, length in enumerate((3, 1)):
        arr = np.full((length, 4), i + 1, dtype=np.float32)
        p = tmp_path / f"emb{i}.npy"
        np.save(p, arr)
        paths.append(str(p))
    encoder.client.predict.side_effect = [({"value": p},) for p in paths]

    tensor, lengths = encoder.__call__(["a", "b"])

    assert encoder.client.predict.call_count == 2
    assert lengths == [3, 1]
    assert tensor.shape == (2, 3, 4)
    # row 0 comes from the first prompt's unpadded array
    assert tensor[0, 0, 0].item() == 1.0
    assert tensor[1, 0, 0].item() == 2.0
    assert tensor[1, 2, 0].item() == 0.0  # padded
