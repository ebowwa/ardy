# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Deterministic denoiser benchmark for CPU-only boards (BC-250 / gfx1013).

Loads the ARDY model with **no text encoder** (``text_encoder=False``) and
replaces it with a fixed stub, so every round measures pure denoiser cost with
identical inputs — the right target for board-side optimization. Text-encoder
latency belongs to the serving machine (see run_text_encoder_server.py).

Identity: every round reports the md5 of the decoded ``posed_joints`` so a
config change that alters numerics is visible (e.g. quantized vs fp32), not
hidden inside a timing number.

Examples:
    python scripts/bench_board.py --model Core-RP-20FPS-Horizon40 --rounds 3
    python scripts/bench_board.py --threads 16 --quantization torchao-int8wo
    python scripts/bench_board.py --diffusion-steps 4 --duration 2.0
"""

import argparse
import hashlib
import time

import numpy as np
import torch


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--model", default="Core-RP-20FPS-Horizon40", help="Model name (see registry).")
    parser.add_argument("--checkpoints-dir", default=None, help="Local checkpoints dir (else CHECKPOINTS_DIR env).")
    parser.add_argument("--prompt", default="benchmark stub prompt", help="Stub text (never encoded).")
    parser.add_argument("--duration", type=float, default=2.0, help="Seconds of motion to generate.")
    parser.add_argument("--diffusion-steps", type=int, default=None, help="Denoising steps (default: all).")
    parser.add_argument("--rounds", type=int, default=3, help="Timed rounds (>=2 recommended).")
    parser.add_argument("--seed", type=int, default=1234, help="Seed for every round (identical inputs).")
    parser.add_argument("--threads", type=int, default=None, help="torch.set_num_threads value.")
    parser.add_argument(
        "--quantization",
        choices=("none", "torchao-int8wo"),
        default="none",
        help="Quantize the denoiser's Linear layers before timing.",
    )
    parser.add_argument("--device", default="cpu", help="Torch device (boards: cpu).")
    parser.add_argument("--cfg-weight", type=float, default=2.0, help="Text CFG weight (generate.py default: 2.0).")
    return parser.parse_args()


def stub_text_encoder(texts, dim=4096):
    """Fixed fake embeddings: real shapes, zero encoder cost, identical every call."""
    feat = torch.zeros(len(texts), 1, dim)
    return feat, [1] * len(texts)


def main():
    args = parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)

    from ardy.model.load_model import load_model
    from ardy.model.loading import get_env_var
    from ardy.model.registry import resolve_model_name

    checkpoints_dir = args.checkpoints_dir or get_env_var("CHECKPOINTS_DIR")
    resolved = resolve_model_name(args.model, checkpoints_dir=checkpoints_dir)
    print(f"loading {resolved} on {args.device} (threads={torch.get_num_threads()}) ...")
    model = load_model(
        resolved,
        device=args.device,
        checkpoints_dir=checkpoints_dir,
        text_encoder=False,
    )
    model.text_encoder = stub_text_encoder

    if args.quantization == "torchao-int8wo":
        from torchao.quantization import Int8WeightOnlyConfig, quantize_

        t0 = time.time()
        quantize_(model.denoiser, Int8WeightOnlyConfig())
        print(f"denoiser int8wo quantization: {time.time() - t0:.1f}s")

    fps = model.motion_rep.fps
    num_frames = int(args.duration * fps)
    num_base_steps = int(model.diffusion.num_base_steps)
    steps = args.diffusion_steps or num_base_steps
    print(f"fps={fps} frames={num_frames} denoising_steps={steps}/{num_base_steps}")

    texts = [args.prompt]
    lengths = torch.tensor([num_frames] * len(texts), device=args.device)
    from ardy.motion_rep.tools import length_to_mask

    pad_mask = length_to_mask(lengths)
    first_heading = torch.zeros(len(texts), device=args.device)
    motion_mask, observed_motion = None, None

    rates = []
    identity = None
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
            )
            output = model.motion_rep.inverse(motion, is_normalized=True)
        elapsed = time.time() - t0
        joints = output["posed_joints"].detach().cpu().numpy()
        identity = hashlib.md5(joints.tobytes()).hexdigest()[:12]
        rates.append(elapsed)
        print(
            f"round {round_index}: {elapsed:.2f}s  joints_md5={identity}  "
            f"frames/s={num_frames / elapsed:.2f}"
        )

    rates = np.array(rates)
    body = rates[1:] if args.rounds > 1 else rates
    print(
        f"\nSUMMARY model={resolved} device={args.device} threads={torch.get_num_threads()} "
        f"quant={args.quantization} steps={steps} frames={num_frames} rounds={args.rounds} "
        f"s/round median={np.median(body):.2f} min={body.min():.2f} max={body.max():.2f}"
    )


def seed_everything_local(seed: int) -> None:
    import random

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


if __name__ == "__main__":
    main()
