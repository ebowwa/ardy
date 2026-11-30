# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Verify a quantized text encoder against the bf16 reference build.

Gate: for every probe prompt, cosine(bf16 embedding, quantized embedding) must
clear the threshold (default 0.995). Mean-pooled LLM2Vec embeddings are long
and dense, so a real quantization regression (wrong adapter, wrong prompt
template, broken int8 path) shows up as a large cosine drop, not a nudge.

Reference embeddings come from the merged bf16 build on CPU (mmap-loaded, one
prompt at a time — slow but exact); candidate is whatever TEXT_ENCODER_QUANTIZATION
points at (e.g. int8wo on MPS). Results are cached to JSON so the gate can be
re-run against additional candidates without re-encoding the reference.

Example:
    TEXT_ENCODERS_DIR=... python scripts/verify_text_encoder_quantization.py \
        --candidate-quantization int8wo --candidate-device mps
"""

import argparse
import json
import os
import time

PROBE_PROMPTS = [
    "A person walks forward in a straight line.",
    "A person walks and falls to the ground.",
    "A person does a cartwheel.",
    "A person sits down slowly.",
    "A person runs in a circle with arms swinging.",
    "The person stands still, breathing.",
]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--merged-dir", required=True, help="Merged bf16 build (reference).")
    parser.add_argument("--supervised-dir", default=None, help="Live supervised LoRA dir (reference applies it).")
    parser.add_argument(
        "--candidate-quantization",
        default="int8wo",
        help="Quantization for the candidate (int8wo). 'none' = bf16 candidate device check only.",
    )
    parser.add_argument("--candidate-device", default="mps", help="Candidate device (mps/cpu).")
    parser.add_argument(
        "--candidate-url",
        default=None,
        help="Verify the SERVED path instead: query this text-encoder server (gradio).",
    )
    parser.add_argument("--threshold", type=float, default=0.995)
    parser.add_argument("--out", default="text_encoder_quant_check.json", help="JSON results path.")
    parser.add_argument(
        "--reference-cache",
        default=None,
        help="npz file to store/reuse the bf16 reference embeddings (the reference "
        "pass is the slow one; reuse it across candidate runs).",
    )
    parser.add_argument("--text-encoders-dir", default=None, help="TEXT_ENCODERS_DIR override for the candidate load.")
    return parser.parse_args()


def cosine(a, b):
    import numpy as np

    a = a.flatten().astype("float64")
    b = b.flatten().astype("float64")
    denom = (np.linalg.norm(a) * np.linalg.norm(b)) or 1.0
    return float((a @ b) / denom)


def build_encoder(quantization, device, merged_dir, supervised_dir, text_encoders_dir):
    from ardy.model.llm2vec.llm2vec_wrapper import LLM2VecEncoder

    if text_encoders_dir:
        os.environ["TEXT_ENCODERS_DIR"] = text_encoders_dir
    return LLM2VecEncoder(
        base_model_name_or_path=merged_dir,
        peft_model_name_or_path=supervised_dir,
        dtype="bfloat16",
        llm_dim=4096,
        device=device,
        quantization=quantization,
    )


def main():
    args = parse_args()
    import torch

    results = {"threshold": args.threshold, "prompts": PROBE_PROMPTS, "entries": {}}

    import numpy as np

    ref_embeds = None
    if args.reference_cache and os.path.exists(args.reference_cache):
        cached = np.load(args.reference_cache)
        if len(cached.files) == len(PROBE_PROMPTS):
            ref_embeds = [cached[k] for k in cached.files]
            print(f"reference: loaded {len(ref_embeds)} embeddings from cache {args.reference_cache}")
    if ref_embeds is None:
        print(f"reference: {args.merged_dir} (bf16 cpu) + supervised={args.supervised_dir}")
        reference = build_encoder(None, "cpu", args.merged_dir, args.supervised_dir, None)
        ref_embeds = []
        t0 = time.time()
        for prompt in PROBE_PROMPTS:
            tensor, length = reference(prompt)
            length = length[0] if isinstance(length, (list, tuple)) else length
            ref_embeds.append(tensor[:length].float().numpy())
        print(f"reference encoded {len(PROBE_PROMPTS)} prompts in {time.time() - t0:.1f}s")
        if args.reference_cache:
            np.savez(args.reference_cache, **{f"p{i}": e for i, e in enumerate(ref_embeds)})
            print(f"reference cached to {args.reference_cache}")
        # Free the 16 GB reference before loading the candidate.
        del reference

    if args.candidate_url:
        from ardy.model.text_encoder_api import TextEncoderAPI

        print(f"candidate: SERVED path {args.candidate_url}")
        candidate = TextEncoderAPI(args.candidate_url)
        candidate_embeds = []
        t0 = time.time()
        for prompt in PROBE_PROMPTS:
            tensor, lengths = candidate(prompt)
            length = lengths[0] if isinstance(lengths, (list, tuple)) else lengths
            candidate_embeds.append(tensor[:length].float().numpy())
        encode_time = time.time() - t0
        print(f"candidate encoded {len(PROBE_PROMPTS)} prompts in {encode_time:.1f}s (server)")
    else:
        print(f"candidate: quantization={args.candidate_quantization} device={args.candidate_device}")
        candidate = build_encoder(
            args.candidate_quantization, args.candidate_device, args.merged_dir, args.supervised_dir, args.text_encoders_dir
        )
        candidate_embeds = []
        t0 = time.time()
        for prompt in PROBE_PROMPTS:
            tensor, lengths = candidate(prompt)
            length = lengths[0] if isinstance(lengths, (list, tuple)) else lengths
            candidate_embeds.append(tensor[:length].float().numpy())
        encode_time = time.time() - t0
        print(f"candidate encoded {len(PROBE_PROMPTS)} prompts in {encode_time:.1f}s")

    scores = []
    for prompt, ref, cand in zip(PROBE_PROMPTS, ref_embeds, candidate_embeds):
        score = cosine(ref, cand)
        scores.append(score)
        status = "PASS" if score >= args.threshold else "FAIL"
        print(f"  [{status}] cos={score:.5f}  {prompt[:60]}")
        results["entries"][prompt] = score

    minimum = min(scores)
    mean = float(np.mean(scores))
    verdict = minimum >= args.threshold
    results.update(
        {
            "candidate_quantization": args.candidate_url or args.candidate_quantization,
            "candidate_device": args.candidate_url or args.candidate_device,
            "candidate_encode_s_total": encode_time,
            "candidate_encode_s_mean": encode_time / len(PROBE_PROMPTS),
            "cos_min": minimum,
            "cos_mean": mean,
            "verdict": "PASS" if verdict else "FAIL",
        }
    )
    with open(args.out, "w") as fh:
        json.dump(results, fh, indent=2)
    print(
        f"\nVERDICT: {'PASS' if verdict else 'FAIL'}  cos_min={minimum:.5f} cos_mean={mean:.5f} "
        f"threshold={args.threshold} -> {args.out}"
    )
    raise SystemExit(0 if verdict else 3)


if __name__ == "__main__":
    main()
