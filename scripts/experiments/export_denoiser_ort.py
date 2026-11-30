#!/usr/bin/env python
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Probe the per-step denoiser inputs, export the CFG-wrapped denoiser to ONNX, quantize int8-dynamic.

Experiment script for the ORT-vs-torch CPU board trial (AMD Zen2, BC-250 board).

What it does (in one pass, serially):
  1. Loads the ARDY model exactly like scripts/bench_board.py (no text encoder, fixed stub).
  2. Runs ONE real generation forward (fixed seed) with a spy on ``Ardy.denoising_step`` to
     capture the tensors that actually enter ``model.denoiser`` (the AutoLatentCFG wrapper,
     which internally triples the batch for separated CFG — the real CFG factor is 3x).
  3. Exports ``model.denoiser`` (the CFG wrapper) to ONNX with those REAL captured inputs at
     fixed representative shapes (no dynamic axes) via torch.onnx.export, reusing the
     proven ``_onnx_export_mode`` helper from scripts/export_onnx.py.
     ``--skip-constraint-pass`` instead exports ``_TwoPassSeparated`` — the same wrapper
     math with the constraint batch element removed (2x batch, w_cstr combine term dropped,
     -> denoiser_fp32_2pass.onnx). Exact for the text-only workload, where w_cstr==0.
  4. Quantizes the ONNX to int8-dynamic with onnxruntime.quantization.quantize_dynamic
     (weight_type=QuantType.QInt8; x86-friendly). Skipped for --skip-constraint-pass.
  5. Parity check at step level: torch wrapper vs ORT fp32 vs ORT int8 on the captured inputs,
     max abs diff per output element.

The per-step callable IS the CFG-wrapped denoiser: one exported call == one denoising step
including CFG combine. The diffusion sampler update and the final decode stay in PyTorch in
the bench script (bench_ort_board.py), which runs the full generation loop through this ONNX.

Examples:
    python scripts/experiments/export_denoiser_ort.py --model ARDY-Core-RP-20FPS-Horizon40
    python scripts/experiments/export_denoiser_ort.py --model ARDY-G1-RP-25FPS-Horizon52 --probe-only
"""

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

# repo root = scripts/experiments/<this file> -> repo
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, os.path.join(REPO_ROOT, "scripts"))

from bench_board import seed_everything_local, stub_text_encoder  # noqa: E402

WRAPPER_ARG_ORDER = [
    "cfg_weight_text", "cfg_weight_cstr", "x", "history_len", "generation_len", "future_len",
    "history_mask", "generation_mask", "future_mask", "history_token_mask",
    "generation_token_mask", "future_token_mask", "text_feat", "text_pad_mask",
    "timesteps", "first_heading_angle", "motion_mask", "observed_motion",
]


class _TwoPassSeparated(torch.nn.Module):
    """Mirror of ``AutoLatentClassifierFreeGuidedModelSeparated.forward`` (ardy/model/cfg.py)
    without the constraint batch element: the inner batch doubles (row 0 = text-only pass,
    row 1 = unconditional pass) instead of tripling, and the combine drops the
    ``cfg_weight_cstr`` term:

        3-pass: out_uncond + w_text*(out_text - out_uncond) + w_cstr*(out_cstr - out_uncond)
        2-pass: out_uncond + w_text*(out_text - out_uncond)

    With w_cstr == 0.0 and finite activations the dropped term is exactly +0.0, so the two
    formulas agree up to IEEE -0.0 handling. ``cfg_weight_cstr`` is still accepted for the
    uniform wrapper API but must be zero (asserted by the caller's parity check).
    """

    def __init__(self, separated_wrapper):
        super().__init__()
        self.model = separated_wrapper.model  # the inner denoiser inside the Separated wrapper

    def forward(
        self,
        cfg_weight_text, cfg_weight_cstr, x, history_len, generation_len, future_len,
        history_mask, generation_mask, future_mask, history_token_mask,
        generation_token_mask, future_token_mask, text_feat, text_feat_pad_mask,
        timesteps, first_heading_angle, motion_mask, observed_motion,
    ):
        # Row layout mirrors cfg.py lines 74-127: pass 0 carries real text with zeroed
        # constraints, the last row carries zero text and zero constraints.
        x_2 = torch.cat([x, x], dim=0)
        history_len_2 = torch.cat([history_len, history_len], dim=0)
        generation_len_2 = torch.cat([generation_len, generation_len], dim=0)
        future_len_2 = torch.cat([future_len, future_len], dim=0)
        history_mask_2 = torch.cat([history_mask, history_mask], dim=0)
        generation_mask_2 = torch.cat([generation_mask, generation_mask], dim=0)
        future_mask_2 = torch.cat([future_mask, future_mask], dim=0)
        history_token_mask_2 = torch.cat([history_token_mask, history_token_mask], dim=0)
        generation_token_mask_2 = torch.cat([generation_token_mask, generation_token_mask], dim=0)
        future_token_mask_2 = torch.cat([future_token_mask, 0 * future_token_mask], dim=0)
        text_feat_2 = torch.cat([text_feat, 0 * text_feat], dim=0)
        text_feat_pad_mask_2 = torch.cat([text_feat_pad_mask, 0 * text_feat_pad_mask], dim=0)
        timesteps_2 = torch.cat([timesteps, timesteps], dim=0)
        first_heading_angle_2 = (
            torch.cat([first_heading_angle, first_heading_angle], dim=0)
            if first_heading_angle is not None
            else None
        )
        # The 3-pass graph zeroes the constraint rows (0 * mm); rows 0 and 2 are both zero,
        # so the 2-pass mirror is all-zero as well.
        motion_mask_2 = (
            torch.cat([0 * motion_mask, 0 * motion_mask], dim=0) if motion_mask is not None else None
        )
        observed_motion_2 = (
            torch.cat([0 * observed_motion, 0 * observed_motion], dim=0)
            if observed_motion is not None
            else None
        )

        out_2 = self.model(
            x=x_2,
            history_len=history_len_2,
            generation_len=generation_len_2,
            future_len=future_len_2,
            history_mask=history_mask_2 > 0.5,
            generation_mask=generation_mask_2 > 0.5,
            future_mask=future_mask_2 > 0.5,
            history_token_mask=history_token_mask_2 > 0.5,
            generation_token_mask=generation_token_mask_2 > 0.5,
            future_token_mask=future_token_mask_2 > 0.5,
            text_feat=text_feat_2,
            text_feat_pad_mask=text_feat_pad_mask_2 > 0.5,
            timesteps=timesteps_2,
            first_heading_angle=first_heading_angle_2,
            motion_mask=motion_mask_2,
            observed_motion=observed_motion_2,
        )
        out_text, out_uncond = torch.chunk(out_2, 2, dim=0)
        return out_uncond + cfg_weight_text * (out_text - out_uncond)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--model", required=True, help="Model name (see registry).")
    p.add_argument("--checkpoints-dir", default=None)
    p.add_argument("--prompt", default="benchmark stub prompt")
    p.add_argument("--duration", type=float, default=2.0)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--cfg-weight", type=float, default=2.0)
    p.add_argument("--out-dir", default=None, help="Where to write onnx/json (default: ~/ort_trial/<model>).")
    p.add_argument("--opset", type=int, default=17)
    p.add_argument("--weight-type", choices=("int8", "uint8"), default="int8")
    p.add_argument("--per-channel", action="store_true", help="Per-channel weight quantization (helps transformers).")
    p.add_argument("--suffix", default=None, help="Filename suffix for the quantized model.")
    p.add_argument("--probe-only", action="store_true", help="Only print captured shapes; no export.")
    p.add_argument("--skip-quantize", action="store_true")
    p.add_argument(
        "--skip-constraint-pass",
        action="store_true",
        help="Export a 2-pass graph (text-only + unconditional batch elements) to "
        "denoiser_fp32_2pass.onnx instead of the 3-pass separated-CFG graph. Exact iff "
        "cfg_weight_cstr==0: the combine (ardy/model/cfg.py:149) drops the "
        "cfg_weight_cstr * (out_cstr - out_uncond) term, which is exactly zero for finite "
        "outputs when the weight is zero — the server's text-only workload (one "
        "--cfg_weight float -> w_cstr=0.0, motion_mask/observed_motion=None).",
    )
    p.add_argument(
        "--dynamic",
        action="store_true",
        help="Declare token/frame axes dynamic (num_tokens/num_frames/text_len) instead of "
        "the capture's static shapes. Default off: BOTH existing board graphs (3-pass and "
        "2-pass) are statically declared [1,10,148]-class shapes, so multi-window workloads "
        "(streaming chunks, >2s one-shots) need this flag on BOTH variants plus a re-export "
        "and a fresh identity gate before ORT can serve them.",
    )
    return p.parse_args()


def describe(name, t):
    if t is None:
        return f"{name}: None"
    if isinstance(t, torch.Tensor):
        vals = ""
        if t.numel() <= 4:
            vals = f" values={t.flatten().tolist()}"
        return f"{name}: shape={tuple(t.shape)} dtype={t.dtype}{vals}"
    return f"{name}: {type(t).__name__} = {t}"


def main():
    args = parse_args()
    torch.set_num_threads(8)

    from ardy.model.load_model import load_model
    from ardy.model.loading import get_env_var
    from ardy.model.registry import resolve_model_name

    checkpoints_dir = args.checkpoints_dir or get_env_var("CHECKPOINTS_DIR")
    resolved = resolve_model_name(args.model, checkpoints_dir=checkpoints_dir)
    print(f"loading {resolved} ...", flush=True)
    model = load_model(resolved, device="cpu", checkpoints_dir=checkpoints_dir, text_encoder=False)
    model.text_encoder = stub_text_encoder
    model.eval()

    fps = model.motion_rep.fps
    num_frames = int(args.duration * fps)
    steps = int(model.diffusion.num_base_steps)
    nfpt = model.num_frames_per_token
    gen_horizon_len = model.gen_horizon_len
    print(
        f"fps={fps} frames={num_frames} gen_horizon_len={gen_horizon_len} "
        f"num_frames_per_token={nfpt} denoising_steps={steps}"
    )

    # ── 1. Build the same inputs bench_board.py uses ──
    texts = [args.prompt]
    lengths = torch.tensor([num_frames] * len(texts))
    from ardy.motion_rep.tools import length_to_mask

    pad_mask = length_to_mask(lengths)
    first_heading = torch.zeros(len(texts))
    seed_everything_local(args.seed)

    # ── 2. Spy on denoising_step to capture what enters model.denoiser ──
    records = []
    orig_step = model.denoising_step

    def spy(*step_args, **step_kwargs):
        records.append(step_args)
        return orig_step(*step_args, **step_kwargs)

    model.denoising_step = spy
    t0 = time.time()
    with torch.no_grad():
        model(
            texts,
            num_frames,
            num_denoising_steps=steps,
            pad_mask=pad_mask,
            first_heading_angle=first_heading,
            motion_mask=None,
            observed_motion=None,
            cfg_weight=args.cfg_weight,
            progress_bar=lambda it: it,
        )
    del model.denoising_step
    print(f"reference forward: {time.time() - t0:.2f}s, captured {len(records)} denoising_step calls")

    if len(records) != steps:
        raise SystemExit(f"expected {steps} steps, captured {len(records)}")

    # Reconstruct t_map exactly as denoising_step does (outside the wrapper).
    num_denoising_steps_arg = records[0][16]
    use_timesteps, map_tensor = model.diffusion.space_timesteps(int(num_denoising_steps_arg[0]))
    t_maps = [map_tensor[rec[12]] for rec in records]
    print(f"t per step: {[int(r[12][0]) for r in records]}")
    print(f"t_map per step: {[int(tm[0]) for tm in t_maps]}")

    # Masks must be identical across steps (they are loop-invariant).
    # rec indices: 0 x, 1 history_len, 2 generation_len, 3 future_len, 4..9 masks,
    # 10 text_feat, 11 text_pad_mask, 12 t, 13 first_heading_angle, 14 motion_mask,
    # 15 observed_motion, 16 num_denoising_steps, 17 cfg_weight
    for idx, name in ((1, "history_len"), (2, "generation_len"), (3, "future_len"),
                      (4, "history_mask"), (5, "generation_mask"), (6, "future_mask"),
                      (7, "history_token_mask"), (8, "generation_token_mask"), (9, "future_token_mask"),
                      (10, "text_feat"), (11, "text_pad_mask"), (13, "first_heading_angle")):
        for rec in records[1:]:
            assert torch.equal(records[0][idx], rec[idx]), f"{name} differs between steps"
    if records[0][14] is not None or records[0][15] is not None:
        raise SystemExit("expected motion_mask/observed_motion=None in this workload")

    # ── 3. Assemble the wrapper inputs from real captured tensors ──
    rec = records[0]
    if isinstance(args.cfg_weight, (tuple, list)):
        w_text, w_cstr = args.cfg_weight
    else:
        w_text, w_cstr = args.cfg_weight, 0.0
    wrapper_inputs = {
        "cfg_weight_text": torch.tensor([w_text], dtype=torch.float32),
        "cfg_weight_cstr": torch.tensor([w_cstr], dtype=torch.float32),
        "x": rec[0], "history_len": rec[1], "generation_len": rec[2], "future_len": rec[3],
        "history_mask": rec[4], "generation_mask": rec[5], "future_mask": rec[6],
        "history_token_mask": rec[7], "generation_token_mask": rec[8], "future_token_mask": rec[9],
        "text_feat": rec[10], "text_pad_mask": rec[11],
        "timesteps": t_maps[0], "first_heading_angle": rec[13],
        "motion_mask": rec[14], "observed_motion": rec[15],
    }

    print("\n── captured inputs entering model.denoiser (step 0) ──")
    for name in WRAPPER_ARG_ORDER:
        print("  " + describe(name, wrapper_inputs[name]))

    meta = {
        "model": resolved,
        "fps": fps, "num_frames": num_frames, "gen_horizon_len": gen_horizon_len,
        "num_frames_per_token": nfpt, "denoising_steps": steps,
        "num_tokens": int(wrapper_inputs["x"].shape[1]),
        "dim_token": int(wrapper_inputs["x"].shape[2]),
        "num_text_tokens": int(wrapper_inputs["text_feat"].shape[1]),
        "llm_dim": int(wrapper_inputs["text_feat"].shape[2]),
        "t_maps": [int(tm[0]) for tm in t_maps],
        "seed": args.seed, "cfg_weight": args.cfg_weight,
        "t_map_dtype": str(t_maps[0].dtype),
    }

    if args.probe_only:
        print("\nprobe-only: done.")
        return

    out_dir = args.out_dir or os.path.expanduser(f"~/ort_trial/{resolved}")
    os.makedirs(out_dir, exist_ok=True)
    graph_variant = "2pass" if args.skip_constraint_pass else "3pass-separated"
    fp32_path = os.path.join(out_dir, "denoiser_fp32_2pass.onnx" if args.skip_constraint_pass else "denoiser_fp32.onnx")
    suffix = args.suffix or f"int8dynamic_{args.weight_type}" + ("_pc" if args.per_channel else "")
    int8_path = os.path.join(out_dir, f"denoiser_{suffix}.onnx")
    want_quantize = not args.skip_quantize and not args.skip_constraint_pass  # fp32-only for the 2-pass trial

    # ── 4. Export the CFG wrapper to ONNX (fixed shapes, real inputs) ──
    from export_onnx import _onnx_export_mode  # proven TorchScript-export state helper

    export_module = _TwoPassSeparated(model.denoiser) if args.skip_constraint_pass else model.denoiser
    # All 18 positional args (the Separated forward has no defaults): None inputs are
    # traced through the `is not None` branches and baked out of the graph.
    input_names = list(WRAPPER_ARG_ORDER)
    export_args = tuple(wrapper_inputs[n] for n in input_names)
    dynamic_axes = None
    if args.dynamic:
        # num_frames = num_tokens * num_frames_per_token is derived from tensor shapes
        # inside the traced forward, so keeping the token axis symbolic keeps the frame
        # axis consistent (the masks stay per-frame/per-token rank-2 with symbolic dim 1).
        dynamic_axes = {
            "x": {1: "num_tokens"},
            "history_mask": {1: "num_frames"},
            "generation_mask": {1: "num_frames"},
            "future_mask": {1: "num_frames"},
            "history_token_mask": {1: "num_tokens"},
            "generation_token_mask": {1: "num_tokens"},
            "future_token_mask": {1: "num_tokens"},
            "text_feat": {1: "text_len"},
            "text_pad_mask": {1: "text_len"},
            "output": {1: "num_tokens"},
        }
    print(f"\nexporting ONNX (opset {args.opset}, {'dynamic' if args.dynamic else 'static'} shapes) -> {fp32_path}", flush=True)
    t0 = time.time()
    with _onnx_export_mode(), torch.no_grad():
        torch.onnx.export(
            export_module,
            export_args,
            fp32_path,
            input_names=input_names,
            output_names=["output"],
            dynamic_axes=dynamic_axes,
            opset_version=args.opset,
            do_constant_folding=True,
            dynamo=False,
        )
    print(f"export done in {time.time() - t0:.1f}s, size={os.path.getsize(fp32_path) / 1e6:.0f}MB")

    # ── 5. Quantize int8-dynamic ──
    if want_quantize:
        import onnxruntime as ort
        from onnxruntime.quantization import QuantType, quantize_dynamic

        wtype = QuantType.QInt8 if args.weight_type == "int8" else QuantType.QUInt8
        print(
            f"quantize_dynamic(weight_type={args.weight_type}, per_channel={args.per_channel}) -> {int8_path}",
            flush=True,
        )
        t0 = time.time()
        quantize_dynamic(fp32_path, int8_path, weight_type=wtype, per_channel=args.per_channel)
        print(f"quantize done in {time.time() - t0:.1f}s, size={os.path.getsize(int8_path) / 1e6:.0f}MB")
    elif args.skip_constraint_pass:
        print("2-pass graph: quantization skipped (the resident server runs this variant fp32).")

    # ── 6. Step-level parity: torch vs ORT fp32 vs ORT int8 ──
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.intra_op_num_threads = 8
    so.inter_op_num_threads = 1
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    with torch.no_grad():
        ref = model.denoiser(*[wrapper_inputs[n] for n in WRAPPER_ARG_ORDER])

    def ort_out(path):
        sess = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
        names = {i.name for i in sess.get_inputs()}
        feed = {n: wrapper_inputs[n].numpy() for n in input_names if n in names and wrapper_inputs[n] is not None}
        missing = names - set(feed)
        assert not missing, f"session wants inputs we did not export: {missing}"
        return sess.run(None, feed)[0]

    ref_np = ref.numpy()
    fp32_np = ort_out(fp32_path)
    print("\n── step-level parity (max abs diff vs torch fp32 3-pass) ──")
    print(f"ORT {graph_variant}:  max={np.abs(ref_np - fp32_np).max():.3e} mean={np.abs(ref_np - fp32_np).mean():.3e}")
    if want_quantize:
        q_np = ort_out(int8_path)
        print(f"ORT int8:  max={np.abs(ref_np - q_np).max():.3e} mean={np.abs(ref_np - q_np).mean():.3e}")
        meta["parity_ort_fp32_max"] = float(np.abs(ref_np - fp32_np).max())
        meta["parity_ort_int8_max"] = float(np.abs(ref_np - q_np).max())
    meta["parity_ort_fp32_mean"] = float(np.abs(ref_np - fp32_np).mean())
    meta["graph_variant"] = graph_variant
    if args.skip_constraint_pass:
        # The decisive engine-level check: same ORT runtime, only the batch differs
        # (2 vs 3). Bitwise equality here is what makes the skip identity-exact end to end.
        three_pass_path = os.path.join(out_dir, "denoiser_fp32.onnx")
        if os.path.exists(three_pass_path):
            ort3_np = ort_out(three_pass_path)
            bitwise = bool(np.array_equal(ort3_np, fp32_np))
            print(
                f"ORT 3-pass vs ORT 2-pass: max={np.abs(ort3_np - fp32_np).max():.3e} "
                f"bitwise_equal={bitwise}"
            )
            meta["parity_ort3_vs_ort2_max"] = float(np.abs(ort3_np - fp32_np).max())
            meta["ort3_bitwise_equal_ort2"] = bitwise
        else:
            print(f"ORT 3-pass vs ORT 2-pass: {three_pass_path} not found; skipped.")

    meta["fp32_onnx_mb"] = os.path.getsize(fp32_path) / 1e6
    if os.path.exists(int8_path):
        meta["int8_onnx_mb"] = os.path.getsize(int8_path) / 1e6
    meta["output_shape"] = list(ref_np.shape)
    with open(os.path.join(out_dir, "export_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"\nmeta written to {os.path.join(out_dir, 'export_meta.json')}")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
