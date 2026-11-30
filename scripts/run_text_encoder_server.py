# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import argparse
import os
import sys
import tempfile

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import gradio as gr
import numpy as np
from get_gradio_theme import get_gradio_theme

from ardy.model.load_model import load_text_encoder

os.environ.setdefault("HF_ENABLE_PARALLEL_LOADING", "YES")

DEFAULT_TEXT = "A person walks and falls to the ground."
DEFAULT_SERVER_NAME = "0.0.0.0"
DEFAULT_SERVER_PORT = 9550
# gradio 6 only serves files from the CWD or the SYSTEM temp dir; /tmp is not
# the system temp on macOS (/var/folders/.../T is), so derive from tempfile.
DEFAULT_TMP_FOLDER = os.path.join(tempfile.gettempdir(), "text_encoder") + os.sep
DEFAULT_CACHE_DIR = os.path.expanduser("~/.cache/ardy/text_embeddings")


class DemoWrapper:
    def __init__(self, text_encoder, tmp_folder, cache=None):
        self.text_encoder = text_encoder
        self.tmp_folder = tmp_folder
        self.cache = cache

    def __call__(self, text, filename, progress=gr.Progress()):
        # Compute text embedding (optionally through the disk-backed cache:
        # repeated prompts skip the encoder entirely).
        if self.cache is not None:
            tensor, lengths = self.cache.get_or_encode([text], self.text_encoder)
            embedding = tensor[0, : lengths[0]]
        else:
            tensor, length = self.text_encoder(text)
            embedding = tensor[:length]
        embedding = embedding.cpu().numpy()

        # Save text embedding
        path = os.path.join(self.tmp_folder, filename)
        np.save(path, embedding)

        output_title = gr.Markdown(visible=True)
        output_text = gr.Markdown(visible=True, value=f"Text: {text}")
        download = gr.DownloadButton(visible=True, value=path)
        return download, output_title, output_text


def download_file():
    return gr.DownloadButton()


def _get_env(name, default):
    return os.getenv(name, default)


def parse_args():
    parser = argparse.ArgumentParser(description="Run text encoder Gradio server.")
    parser.add_argument(
        "--host",
        default=_get_env("GRADIO_SERVER_NAME", DEFAULT_SERVER_NAME),
    )
    parser.add_argument(
        "--port",
        type=int,
        default=int(_get_env("GRADIO_SERVER_PORT", DEFAULT_SERVER_PORT)),
    )
    parser.add_argument(
        "--tmp-folder",
        default=_get_env("TEXT_ENCODER_TMP_FOLDER", DEFAULT_TMP_FOLDER),
    )
    parser.add_argument(
        "--fp32",
        action="store_true",
        help="Uses fp32 for the text encoder rather than the default bfloat16.",
    )
    parser.add_argument(
        "--device",
        default=_get_env("TEXT_ENCODER_DEVICE", None),
        help='Device for the text encoder, e.g. "cpu", "cuda" or "cuda:1". Defaults to cuda if available, else cpu.',
    )
    parser.add_argument(
        "--quantization",
        choices=("none", "int8", "int8wo", "int4wo"),
        default=_get_env("TEXT_ENCODER_QUANTIZATION", "none"),
        help="Local encoder weight quantization: 'int8' is bitsandbytes (CUDA only); "
        "'int8wo'/'int4wo' are torchao weight-only (MPS/CPU/CUDA; measure int4 on CPU).",
    )
    parser.add_argument(
        "--cache-dir",
        default=_get_env("TEXT_ENCODER_CACHE_DIR", DEFAULT_CACHE_DIR),
        help="Disk cache for prompt embeddings (default ~/.cache/ardy/text_embeddings).",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Disable the embedding cache (encode every prompt).",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    theme, css = get_gradio_theme()
    os.makedirs(args.tmp_folder, exist_ok=True)
    text_encoder = load_text_encoder(
        mode="local",
        fp32=args.fp32,
        device=args.device,
        quantization=args.quantization,
    )

    cache = None
    if not args.no_cache:
        from scripts.interactive_demo.embedding_cache import EmbeddingCache

        # Namespace by quantization so an int8 build can never serve a bf16
        # prompt's embedding (and vice versa) — the versioned-key rule.
        namespace = f"llm2vec-mntp-supervised:{args.quantization or 'bf16'}"
        cache = EmbeddingCache(cache_dir=args.cache_dir, namespace=namespace)
        print(f"embedding cache: {args.cache_dir} (namespace {namespace})")

    demo_wrapper_fn = DemoWrapper(text_encoder, args.tmp_folder, cache=cache)

    # Prewarm: the first encode of a NEW SEQUENCE SHAPE pays kernel-autotune cost
    # (~10s+ on MPS, multi-second on CPU) even after another shape is warm, so
    # warm a short / medium / long prompt at startup — that covers most single
    # motion prompts and keeps every client call inside HTTP timeouts. All three
    # drop into the cache.
    try:
        for i, prompt in enumerate((
            DEFAULT_TEXT,
            "A person walks.",
            "A person walks quickly across the room, turns around, and comes back.",
        )):
            demo_wrapper_fn(prompt, f"prewarm{i}.npy")
        print("prewarmed encoder (3 shapes)", flush=True)
    except Exception as error:  # non-fatal: a failed prewarm still serves requests
        print(f"prewarm failed (non-fatal): {error!r}", flush=True)

    with gr.Blocks(title="Text encoder", css=css, theme=theme) as demo:
        gr.Markdown("# Text encoder: LLM2Vec")
        gr.Markdown("## Description")
        gr.Markdown("Get a embeddings from a text.")

        gr.Markdown("## Inputs")
        with gr.Row():
            text = gr.Textbox(
                placeholder="Type the motion you want to generate with a sentence",
                show_label=True,
                label="Text prompt",
                value=DEFAULT_TEXT,
                type="text",
            )
        with gr.Row(scale=3):
            with gr.Column(scale=1):
                btn = gr.Button("Encode", variant="primary")
            with gr.Column(scale=1):
                clear = gr.Button("Clear", variant="secondary")
            with gr.Column(scale=3):
                pass

        output_title = gr.Markdown("## Outputs", visible=False)
        output_text = gr.Markdown("", visible=False)
        with gr.Row(scale=3):
            with gr.Column(scale=1):
                download = gr.DownloadButton("Download", variant="primary", visible=False)
            with gr.Column(scale=4):
                pass

        filename = gr.Textbox(
            visible=False,
            value="embedding.npy",
        )

        def clear_fn():
            return [
                gr.DownloadButton(visible=False),
                gr.Markdown(visible=False),
                gr.Markdown(visible=False),
            ]

        outputs = [download, output_title, output_text]

        gr.on(
            triggers=[text.submit, btn.click],
            fn=clear_fn,
            inputs=None,
            outputs=outputs,
        ).then(
            fn=demo_wrapper_fn,
            inputs=[text, filename],
            outputs=outputs,
        )

        download.click(
            fn=download_file,
            inputs=None,
            outputs=[download],
        )
        clear.click(fn=clear_fn, inputs=None, outputs=outputs)

    demo.launch(
        server_name=args.host,
        server_port=args.port,
        allowed_paths=[args.tmp_folder],
    )


if __name__ == "__main__":
    main()
