#!/usr/bin/env python
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Full-generation identity + speed gate for the 2-pass (no-constraint) ORT denoiser.

Runs the resident server's EXACT pipeline — generate_server.generate_one with the real API
text encoder, identical seeding/postprocess/md5 accounting — against a specific ONNX graph
by passing its path into generate_server._maybe_apply_ort. The printed joints_md5 is there-
fore directly comparable with the live service's HTTP output (e.g. Core seed-7
"A person waves hello." -> 37f51d98b5591ca56ec1ec537fe48b3f on the 3-pass graph).

Each --onnx occurrence loads the model fresh (torch weights released once the session
builds), runs --rounds deterministic generations, and reports per-round md5 + timings; the
NPZ of every round lands in ARDY_OUT_DIR (default /home/user/ardy-out) for
scripts/compare_motions.py. Run generations serially — this is a timed board trial.

Examples:
  # 3-pass reference, then the 2-pass variant, same prompt/seed:
  python scripts/experiments/verify_twopass_identity.py --model ARDY-Core-RP-20FPS-Horizon40 \
      --onnx ~/ort_trial/ARDY-Core-RP-20FPS-Horizon40/denoiser_fp32.onnx \
      --onnx ~/ort_trial/ARDY-Core-RP-20FPS-Horizon40/denoiser_fp32_2pass.onnx \
      --prompt "A person waves hello." --seed 7 --rounds 2
"""

import argparse
import gc
import os
import sys

import torch

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, os.path.join(REPO_ROOT, "scripts"))

import generate_server as gs  # noqa: E402  (reuses the server's exact generation path)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--model", required=True)
    p.add_argument("--checkpoints-dir", default=None)
    p.add_argument("--prompt", default="A person waves hello.")
    p.add_argument("--duration", type=float, default=2.0)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--rounds", type=int, default=2)
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--onnx", action="append", required=True,
                   help="ONNX graph to test through the full server pipeline; repeatable, run serially.")
    p.add_argument("--expect-md5", default=None, help="If set, each round's md5 must match.")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    torch.set_num_threads(args.threads)
    if args.checkpoints_dir:
        gs.CHECKPOINTS_DIR = args.checkpoints_dir

    from ardy.model.load_model import load_model
    from ardy.model.registry import resolve_model_name

    resolved = resolve_model_name(args.model, checkpoints_dir=gs.CHECKPOINTS_DIR)
    text_encoder = gs._build_text_encoder()
    gs.SHARED_TEXT_ENCODER = text_encoder
    print(f"model={resolved} prompt={args.prompt!r} seed={args.seed} rounds={args.rounds} "
          f"out_dir={gs.OUTPUT_DIR}", flush=True)

    failures = 0
    for onnx in args.onnx:
        label = os.path.basename(onnx)
        print(f"\n=== {label} ===", flush=True)
        model = load_model(resolved, device="cpu", checkpoints_dir=gs.CHECKPOINTS_DIR,
                           text_encoder=text_encoder)
        model.text_encoder = gs.TimedTextEncoder(model.text_encoder)
        backend, path = gs._maybe_apply_ort(model, resolved, onnx_path=os.path.expanduser(onnx))
        if backend != "ort-fp32":
            print(f"FAILED: ORT swap did not take for {onnx}", flush=True)
            failures += 1
            continue
        shim = model._modules["denoiser"]
        md5s = []
        for r in range(args.rounds):
            res = gs.generate_one(model, resolved, args.prompt, args.duration, args.seed, None, backend)
            md5s.append(res["joints_md5"])
            print(f"round {r}: md5={res['joints_md5']} timings={res['timings']}", flush=True)
        consistent = len(set(md5s)) == 1
        expect_ok = args.expect_md5 is None or md5s[0] == args.expect_md5
        print(f"SUMMARY graph={label} sessions=3pass:{shim.session is not None} "
              f"2pass:{shim.session_2pass is not None} md5s={sorted(set(md5s))} "
              f"deterministic={consistent} expect_match={expect_ok} "
              f"twopass_calls_total={shim.twopass_calls} total_calls={shim.calls}", flush=True)
        if not consistent or not expect_ok:
            failures += 1
        del model, shim
        gc.collect()

    print(f"\noverall: {'PASS' if failures == 0 else f'{failures} FAILURES'}", flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
