#!/usr/bin/env python
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Full-generation denoiser benchmark: torch fp32 vs ONNX Runtime fp32 vs ORT int8-dynamic.

Same protocol as scripts/bench_board.py (fixed seed per round, warmup round discarded,
per-round wall time, md5 of posed_joints), but the per-step denoiser call (the CFG-wrapped
module, which internally runs the 3x separated-CFG batch) can be routed through ONNX
Runtime. The diffusion sampler update, mask construction and final decode stay in PyTorch,
so the only delta vs the torch baseline is the denoiser forward itself — a full-generation
apples-to-apples measurement, not a per-step extrapolation.

Identity: every round reports the md5 of decoded posed_joints; --save-npz writes the motion
dict in the scripts/generate.py NPZ format for compare_motions.py.

Examples:
    python scripts/experiments/bench_ort_board.py --model ARDY-Core-RP-20FPS-Horizon40 --mode torch
    python scripts/experiments/bench_ort_board.py --model ARDY-Core-RP-20FPS-Horizon40 \
        --mode ort --onnx ~/ort_trial/ARDY-Core-RP-20FPS-Horizon40/denoiser_fp32.onnx --save-npz ref.npz
"""

import argparse
import hashlib
import time

import numpy as np
import torch


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--model", required=True)
    p.add_argument("--checkpoints-dir", default=None)
    p.add_argument("--prompt", default="benchmark stub prompt")
    p.add_argument("--duration", type=float, default=2.0)
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--device", default="cpu")
    p.add_argument("--cfg-weight", type=float, default=2.0)
    p.add_argument("--mode", choices=("torch", "ort"), default="torch")
    p.add_argument("--onnx", default=None, help="ONNX path for --mode ort.")
    p.add_argument("--save-npz", default=None, help="Save the round-1 output dict as generate.py-style NPZ.")
    p.add_argument("--label", default=None, help="Row label for the SUMMARY line.")
    return p.parse_args()


def seed_everything_local(seed: int) -> None:
    import random

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class ORTDenoiser:
    """Drop-in replacement for model.denoiser (the CFG wrapper): forwards to ONNX Runtime.

    Attribute access is proxied to the wrapped module so code like
    ``model.denoiser.latent_embedding_dim`` keeps working. Inputs arrive in the wrapper's
    forward order (see denoising_step call site); None motion_mask/observed_motion are skipped
    (they were baked out of the graph at export time).
    """

    def __init__(self, onnx_path, inner, threads=8):
        import onnxruntime as ort

        self._inner = inner
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(onnx_path, so, providers=["CPUExecutionProvider"])
        self.input_names = [i.name for i in self.session.get_inputs()]
        self.calls = 0

    def __getattr__(self, name):
        return getattr(self._inner, name)

    def __call__(
        self,
        cfg_weight_text, cfg_weight_cstr, x, history_len, generation_len, future_len,
        history_mask, generation_mask, future_mask, history_token_mask,
        generation_token_mask, future_token_mask, text_feat, text_feat_pad_mask,
        timesteps, first_heading_angle, motion_mask=None, observed_motion=None,
    ):
        values = {
            "cfg_weight_text": cfg_weight_text, "cfg_weight_cstr": cfg_weight_cstr,
            "x": x, "history_len": history_len, "generation_len": generation_len,
            "future_len": future_len, "history_mask": history_mask,
            "generation_mask": generation_mask, "future_mask": future_mask,
            "history_token_mask": history_token_mask, "generation_token_mask": generation_token_mask,
            "future_token_mask": future_token_mask, "text_feat": text_feat,
            "text_pad_mask": text_feat_pad_mask, "timesteps": timesteps,
            "first_heading_angle": first_heading_angle, "motion_mask": motion_mask,
            "observed_motion": observed_motion,
        }
        feed = {}
        for name in self.input_names:
            t = values[name]
            if t is None:
                raise ValueError(f"session input {name} got None at runtime")
            feed[name] = t.numpy()
        out = self.session.run(None, feed)[0]
        self.calls += 1
        return torch.from_numpy(out)


def npz_value(v):
    if isinstance(v, torch.Tensor):
        return v.detach().cpu().numpy()
    return np.asarray(v)


def main():
    args = parse_args()
    torch.set_num_threads(args.threads)

    from ardy.model.load_model import load_model
    from ardy.model.loading import get_env_var
    from ardy.model.registry import resolve_model_name

    checkpoints_dir = args.checkpoints_dir or get_env_var("CHECKPOINTS_DIR")
    resolved = resolve_model_name(args.model, checkpoints_dir=checkpoints_dir)
    print(f"loading {resolved} on {args.device} (threads={torch.get_num_threads()}) mode={args.mode} ...", flush=True)
    model = load_model(
        resolved,
        device=args.device,
        checkpoints_dir=checkpoints_dir,
        text_encoder=False,
    )
    model.text_encoder = stub_text_encoder()

    if args.mode == "ort":
        assert args.onnx, "--mode ort requires --onnx"
        # Swap in place via _modules: keeps denoising_step/sampler/decode 100% PyTorch,
        # only the per-step CFG-wrapped denoiser forward runs in ORT.
        model._modules["denoiser"] = ORTDenoiser(args.onnx, model.denoiser, threads=args.threads)

    fps = model.motion_rep.fps
    num_frames = int(args.duration * fps)
    num_base_steps = int(model.diffusion.num_base_steps)
    steps = num_base_steps
    print(f"fps={fps} frames={num_frames} denoising_steps={steps}/{num_base_steps}")

    texts = [args.prompt]
    lengths = torch.tensor([num_frames] * len(texts), device=args.device)
    from ardy.motion_rep.tools import length_to_mask

    pad_mask = length_to_mask(lengths)
    first_heading = torch.zeros(len(texts), device=args.device)
    motion_mask, observed_motion = None, None

    rates = []
    identity = None
    npz_saved = False
    for round_index in range(args.rounds):
        seed_everything_local(args.seed)
        t0 = time.time()
        with torch.no_grad():
            motion = model(
                texts,
                num_frames,
                num_denoising_steps=steps,
                pad_mask=pad_mask,
                first_heading_angle=first_heading,
                motion_mask=motion_mask,
                observed_motion=observed_motion,
                cfg_weight=args.cfg_weight,
                progress_bar=lambda it: it,
            )
            output = model.motion_rep.inverse(motion, is_normalized=True)
        elapsed = time.time() - t0
        joints = output["posed_joints"].detach().cpu().numpy()
        identity = hashlib.md5(joints.tobytes()).hexdigest()[:12]
        rates.append(elapsed)
        print(f"round {round_index}: {elapsed:.2f}s  joints_md5={identity}  frames/s={num_frames / elapsed:.2f}", flush=True)
        if round_index == 1 and args.save_npz and not npz_saved:
            arrays = {k: npz_value(v) for k, v in output.items()}
            arrays["fps"] = np.asarray(fps)
            arrays["text"] = np.asarray(args.prompt)
            np.savez(args.save_npz, **arrays)
            npz_saved = True
            print(f"saved npz -> {args.save_npz}", flush=True)

    rates = np.array(rates)
    body = rates[1:] if args.rounds > 1 else rates
    label = args.label or f"{args.mode}"
    ort_calls = getattr(model.denoiser, "calls", None)
    print(
        f"\nSUMMARY label={label} model={resolved} device={args.device} threads={torch.get_num_threads()} "
        f"steps={steps} frames={num_frames} rounds={args.rounds} "
        f"s/round median={np.median(body):.2f} min={body.min():.2f} max={body.max():.2f} "
        f"joints_md5={identity}" + (f" denoiser_calls={ort_calls}" if ort_calls is not None else "")
    )


def stub_text_encoder():
    """Same fixed stub as bench_board.py (kept local to avoid the scripts-dir import here)."""
    def stub(texts, dim=4096):
        feat = torch.zeros(len(texts), 1, dim)
        return feat, [1] * len(texts)
    return stub


if __name__ == "__main__":
    main()
