# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Build a local, token-free LLM2Vec text-encoder directory for ARDY.

Upstream loads ``McGill-NLP/LLM2Vec-Meta-Llama-3-8B-Instruct-mntp`` whose
adapter_config points at the **gated** ``meta-llama/Meta-Llama-3-8B-Instruct``
base. On machines without an accepted-Llama HF token that path dead-ends.

This script reproduces the exact upstream load flow offline:

1. download the byte-identical ungated mirror ``NousResearch/Meta-Llama-3-8B-Instruct``
   as the base (pass ``--base-model`` to use gated meta-llama when a token exists),
2. merge the MNTP LoRA into the bf16 base (exactly what
   ``LLM2Vec.from_pretrained`` does on first load),
3. keep the supervised LoRA **unmerged** next to it (exactly upstream:
   the supervised adapter stays a live LoRA at inference time),
4. write everything under ``$TEXT_ENCODERS_DIR/McGill-NLP/...`` using the same
   names the stock preset expects, so ``TEXT_ENCODERS_DIR=<dir>`` loads it with
   **zero code changes**.

The result also enables ``int8wo`` (torchao int8 weight-only) loading on
MPS/CPU machines where the bf16 base does not fit.

Example:
    TEXT_ENCODERS_DIR=~/text_encoders python scripts/setup_text_encoder_local.py
    # then, on the same machine:
    TEXT_ENCODERS_DIR=~/text_encoders TEXT_ENCODER_QUANTIZATION=int8wo \
        TEXT_ENCODER_DEVICE=mps python scripts/run_text_encoder_server.py
"""

import argparse
import os
import sys

BASE_MIRROR = "NousResearch/Meta-Llama-3-8B-Instruct"
MNTP_REPO = "McGill-NLP/LLM2Vec-Meta-Llama-3-8B-Instruct-mntp"
SUPERVISED_REPO = "McGill-NLP/LLM2Vec-Meta-Llama-3-8B-Instruct-mntp-supervised"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--text-encoders-dir",
        default=os.environ.get("TEXT_ENCODERS_DIR"),
        help="Target root (falls back to TEXT_ENCODERS_DIR). Created if missing.",
    )
    parser.add_argument(
        "--base-model",
        default=BASE_MIRROR,
        help=f"Base model repo id (default: {BASE_MIRROR}; use meta-llama/Meta-Llama-3-8B-Instruct with a token)",
    )
    parser.add_argument(
        "--dtype",
        default="bfloat16",
        choices=("bfloat16", "float16", "float32"),
        help="Storage dtype of the merged build (default bfloat16).",
    )
    parser.add_argument("--device", default="cpu", help="Load/merge device (default cpu).")
    return parser.parse_args()


def main():
    args = parse_args()
    if not args.text_encoders_dir:
        sys.exit("error: pass --text-encoders-dir or set TEXT_ENCODERS_DIR")
    root = os.path.abspath(os.path.expanduser(args.text_encoders_dir))

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    merged_dir = os.path.join(root, MNTP_REPO)
    supervised_dir = os.path.join(root, SUPERVISED_REPO)
    if os.path.exists(os.path.join(merged_dir, "config.json")):
        sys.exit(f"error: {merged_dir} already exists; remove it first to rebuild")

    dtype = getattr(torch, args.dtype)
    print(f"[1/4] downloading + merging MNTP LoRA into {args.base_model} ({args.dtype}) ...")
    model = AutoModelForCausalLM.from_pretrained(
        args.base_model, torch_dtype=dtype, low_cpu_mem_usage=True
    )
    model = PeftModel.from_pretrained(model, MNTP_REPO)
    model = model.merge_and_unload()

    print("[2/4] keeping the supervised LoRA live (upstream behavior) ...")

    os.makedirs(merged_dir, exist_ok=True)
    print(f"[3/4] saving merged build to {merged_dir} ...")
    model.save_pretrained(merged_dir)
    tokenizer = AutoTokenizer.from_pretrained(MNTP_REPO)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.save_pretrained(merged_dir)

    print(f"[4/4] snapshotting supervised adapter to {supervised_dir} ...")
    from huggingface_hub import snapshot_download

    snapshot_download(SUPERVISED_REPO, local_dir=supervised_dir)

    print("\nDone. Run the text-encoder server with:")
    print(f"  TEXT_ENCODERS_DIR={root} TEXT_ENCODER_DEVICE={args.device} \\")
    print(
        "  TEXT_ENCODER_QUANTIZATION=int8wo python scripts/run_text_encoder_server.py"
    )
    print("(drop TEXT_ENCODER_QUANTIZATION for the bf16 build; it needs ~16 GB)")


if __name__ == "__main__":
    main()
