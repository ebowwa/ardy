#!/usr/bin/env python
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Calibrated STATIC int8 retry of the ORT denoiser trial (SmoothQuant-lite).

The int8-dynamic attempt (export_denoiser_ort.py) failed the identity gate because
DynamicQuantizeLinear derives per-call activation scales from outlier channels
(huge per-tensor range -> every other channel quantized to a handful of levels).
This script replaces per-call scales with CALIBRATED ones:

  calibrate  Runs N seed-varied full generations and captures
             (a) the real per-step wrapper inputs feeding model.denoiser (same spy
                 approach as export_denoiser_ort.py; masks/text/heading are
                 loop-invariant, x/timesteps vary per step) -> calib_feeds/*.npz,
                 one npz per (seed, denoising step);
             (b) the per-channel abs-max of every quantizable activation, i.e. the
                 input of every nn.Linear and of the attention qkv projection
                 (a patched _sa_block, since in_proj is an F.linear, not a module)
                 -> calib_stats.json.
  quantize   Optionally folds per-channel activation scales into the preceding
             weights (SmoothQuant-lite: s_j = max|X_j|^a / max|W_:,j|^(1-a);
             X' = X / diag(s), W' = W * diag(s) — mathematically exact in fp32),
             exports the folded wrapper to ONNX (static shapes, same proven
             recipe as export_denoiser_ort.py), then quantize_static with
             QuantFormat.QDQ and a CalibrationDataReader that REPLAYS the
             captured feeds (min-max calibrator) — so every QuantizeLinear gets
             an explicit calibrated range instead of DynamicQuantizeLinear.
             Weight quantization is per-channel (int8) by default.
             Finishes with a full-loop step-level parity report (all denoising
             steps of the calibration seed): torch folded wrapper vs ORT fp32 vs
             ORT int8, plus a per-node scale dump for the failure map.

Both subcommands are read-only wrt the model: the fold lives in instance-level
forward patches / buffer overwrites and never touches checkpoints.

Examples:
    python scripts/experiments/export_denoiser_ort_calibrated.py calibrate \
        --model ARDY-Core-RP-20FPS-Horizon40 \
        --seeds 1234,7,99,2025,555,777,31337,424242
    python scripts/experiments/export_denoiser_ort_calibrated.py quantize \
        --model ARDY-Core-RP-20FPS-Horizon40 --alpha 0.5 --act uint8
"""

import argparse
import glob
import gc
import json
import os
import re
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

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


# ────────────────────────────── capture sites ──────────────────────────────


class CaptureSite:
    """Running per-channel abs-max + signed magnitude histogram of one quantizable activation."""

    HIST_EDGES = np.logspace(-6, 4.7, 513, dtype=np.float64)  # |value| bins

    def __init__(self, name: str):
        self.name = name
        self.channel_absmax: np.ndarray | None = None  # [C] float32
        self.tensor_absmax = 0.0
        self.elements = 0
        self.calls = 0
        self.hist_pos = np.zeros(512, dtype=np.int64)
        self.hist_neg = np.zeros(512, dtype=np.int64)

    def update(self, x: torch.Tensor) -> None:
        with torch.no_grad():
            flat = x.detach().reshape(-1, x.shape[-1])
            absflat = flat.abs()
            ch = absflat.amax(dim=0).cpu().numpy().astype(np.float32)
            self.channel_absmax = ch if self.channel_absmax is None else np.maximum(self.channel_absmax, ch)
            self.tensor_absmax = max(self.tensor_absmax, float(ch.max()))
            self.elements += flat.shape[0]
            self.calls += 1
            a = absflat.numpy().ravel().astype(np.float64)
            f = flat.numpy().ravel()
            pos = a[f > 0]
            neg = a[f < 0]
            if pos.size:
                h, _ = np.histogram(pos, bins=self.HIST_EDGES)
                self.hist_pos += h
            if neg.size:
                h, _ = np.histogram(neg, bins=self.HIST_EDGES)
                self.hist_neg += h

    def percentile_range(self, p: float):
        """Asymmetric (rmin, rmax) from the signed-magnitude histograms."""
        out = []
        for h in (self.hist_pos, self.hist_neg):
            total = int(h.sum())
            if total == 0:
                out.append(0.0)
                continue
            cum = np.cumsum(h)
            # smallest |value| bin edge whose cumulative mass >= p * total
            idx = int(np.searchsorted(cum, p * total))
            idx = min(idx, len(h) - 1)
            lo = self.HIST_EDGES[idx]
            out.append(float(lo))
        return -out[1], out[0]  # (rmin, rmax)

    def summary(self) -> dict:
        c = self.channel_absmax
        pos = c[c > 0]
        return {
            "dim": int(c.shape[0]),
            "tensor_absmax": float(c.max()),
            "channel_median": float(np.median(pos)) if pos.size else 0.0,
            "channel_max_over_median": float(c.max() / np.median(pos)) if pos.size and np.median(pos) > 0 else None,
            "top_channel_absmax": sorted((float(v) for v in c), reverse=True)[:4],
            "calls": self.calls,
            "elements": self.elements,
        }


def register_linear_sites(root: nn.Module, sites: dict) -> None:
    """One site per nn.Linear input, keyed by module qualified name."""
    for name, mod in root.named_modules():
        if isinstance(mod, nn.Linear):
            site = CaptureSite(name)
            sites[name] = site

            def hook(module, args, _site=site):
                _site.update(args[0])

            mod.register_forward_pre_hook(hook)


def patch_sa_block_capture(layer: nn.Module, site: CaptureSite) -> None:
    """Capture the input of the qkv F.linear (== _sa_block input, pre-norm residual)."""
    orig = layer._sa_block

    def wrapped(x, attn_mask):
        site.update(x)
        return orig(x, attn_mask)

    layer._sa_block = wrapped


def attach_all_captures(denoiser: nn.Module) -> dict:
    sites: dict[str, CaptureSite] = {}
    register_linear_sites(denoiser, sites)
    for mod_name, mod in denoiser.named_modules():
        if mod.__class__.__name__ == "SDPATransformerEncoderLayer":
            site = CaptureSite(f"{mod_name}.qkv")
            sites[site.name] = site
            patch_sa_block_capture(mod, site)
    return sites


# ────────────────────────────── SmoothQuant-lite fold ──────────────────────────────


def compute_fold_scale(channel_absmax: np.ndarray, weight: np.ndarray, alpha: float, clamp: float) -> np.ndarray:
    """s_j = max|X_j|^alpha / max|W_:,j|^(1-alpha);  X' = X/s, W' = W*s (per column)."""
    c = channel_absmax.astype(np.float64)
    r = np.abs(weight.astype(np.float64)).max(axis=0)  # [in]
    r_pos = r[r > 0]
    r_med = float(np.median(r_pos)) if r_pos.size else 1.0
    r = np.maximum(r, r_med * 1e-4)
    c_pos = c[c > 0]
    c_med = float(np.median(c_pos)) if c_pos.size else 1.0
    c_floor = np.maximum(c, c_med * 1e-6)
    with np.errstate(all="ignore"):
        s = (c_floor ** alpha) / (r ** (1.0 - alpha))
    s_pos = s[np.isfinite(s) & (s > 0)]
    s_med = float(np.median(s_pos)) if s_pos.size else 1.0
    s = np.clip(np.nan_to_num(s, nan=1.0, posinf=s_med * clamp), s_med / clamp, s_med * clamp)
    dead = channel_absmax <= 0  # never saw a nonzero value (e.g. stubbed text): no migration
    s = np.where(dead, s_med, s)
    s = np.where(np.isfinite(s) & (s > 0), s, 1.0)
    return s.astype(np.float32)


def fold_linear_module(mod: nn.Linear, s: torch.Tensor) -> None:
    """W' = W * diag(s); forward computes F.linear(x/s, W', b) — exact in fp32.

    The input is flattened to 2D before the linear so torch.onnx.export emits a
    Gemm (transB=1, weight [N, K]) instead of a MatMul+Add pair: ORT quantizes
    Gemm weights per-row (axis 0), which the QGemm fusion supports, while MatMul
    weights get per-column (axis 1) QDQ that the MatMulAddFusion transposition
    breaks (unfused fp32 fallback = ~10x slowdown).
    """
    with torch.no_grad():
        mod.weight.data = (mod.weight.data.cpu() * s[None, :].cpu()).to(mod.weight.dtype).to(mod.weight.device)
    mod.register_buffer("_sq_s", s.to(mod.weight.device), persistent=False)

    def folded_forward(inp, _m=mod):
        shp = inp.shape
        y = F.linear(inp.reshape(-1, shp[-1]) / _m._sq_s, _m.weight, _m.bias)
        return y.reshape(shp[:-1] + (_m.weight.shape[0],))

    mod.forward = lambda inp, _m=mod: folded_forward(inp, _m)  # noqa: B023


def flatten_linear_forward(mod: nn.Linear) -> None:
    """2D-flatten forward without weight folding (--no-fold export path)."""
    def flat_forward(inp, _m=mod):
        shp = inp.shape
        y = F.linear(inp.reshape(-1, shp[-1]), _m.weight, _m.bias)
        return y.reshape(shp[:-1] + (_m.weight.shape[0],))

    mod.forward = lambda inp, _m=mod: flat_forward(inp, _m)  # noqa: B023


def fold_sa_block(layer: nn.Module, s: torch.Tensor | None, fp32_attention: bool = False) -> None:
    """Fold the qkv projection: qkv = F.linear(x/s, in_proj_weight * s, bias).

    s=None keeps the weights untouched but still flattens to 2D for the Gemm export.
    fp32_attention divides the q/k and attn/v matmul inputs by 1.0000001 right before
    each SDPA matmul: ORT's MatMulIntegerToFloat fusion would otherwise quantize the
    attention inputs dynamically per call; the division (1e-7 relative, harmless)
    breaks the fusion pattern and keeps attention in fp32.
    """
    if s is not None:
        w_fold = (layer.self_attn.in_proj_weight.data.cpu() * s[None, :].cpu()).to(
            layer.self_attn.in_proj_weight.dtype
        ).to(layer.self_attn.in_proj_weight.device)
        with torch.no_grad():
            layer.self_attn.in_proj_weight.data = w_fold
        layer._sq_s = s.to(w_fold.device)
    nhead, head_dim = layer.nhead, layer.head_dim
    dropout_p = 0.0  # eval-time value of attn_dropout_p
    div_c = 1.0000001

    def folded_sa_block(x, attn_mask):
        bs, seq_len, _ = x.shape
        x2d = x.reshape(-1, x.shape[-1])
        if getattr(layer, "_sq_s", None) is not None:
            x2d = x2d / layer._sq_s
        qkv = F.linear(x2d, layer.self_attn.in_proj_weight, layer.self_attn.in_proj_bias)
        qkv = qkv.reshape(bs, seq_len, -1)
        q, k, v = qkv.chunk(3, dim=-1)
        q = q.view(bs, seq_len, nhead, head_dim).transpose(1, 2)
        k = k.view(bs, seq_len, nhead, head_dim).transpose(1, 2)
        v = v.view(bs, seq_len, nhead, head_dim).transpose(1, 2)
        if fp32_attention:
            q = q / div_c
            k = k / div_c
        attn = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=dropout_p)
        if fp32_attention:
            attn = attn / div_c
            v = v / div_c
        attn = attn.transpose(1, 2).reshape(bs, seq_len, -1)
        attn = layer.self_attn.out_proj(attn)
        return layer.dropout1(attn)

    layer._sa_block = folded_sa_block


# ────────────────────────────── shared model plumbing ──────────────────────────────


def load_ardy_model(args):
    from ardy.model.load_model import load_model
    from ardy.model.loading import get_env_var
    from ardy.model.registry import resolve_model_name

    checkpoints_dir = args.checkpoints_dir or get_env_var("CHECKPOINTS_DIR")
    resolved = resolve_model_name(args.model, checkpoints_dir=checkpoints_dir)
    print(f"loading {resolved} ...", flush=True)
    model = load_model(resolved, device="cpu", checkpoints_dir=checkpoints_dir, text_encoder=False)
    model.text_encoder = stub_text_encoder
    model.eval()
    return model, resolved


def mem_available_gib() -> float:
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 1024 / 1024
    return 0.0


def assert_board_headroom(min_gib: float = 3.0) -> None:
    """Serial-experiments protocol: only start heavy runs with enough free RAM."""
    avail = mem_available_gib()
    print(f"MemAvailable: {avail:.1f} GiB (required >= {min_gib} GiB)", flush=True)
    if avail < min_gib:
        raise SystemExit(
            f"board RAM headroom {avail:.1f} GiB < {min_gib} GiB — another experiment may be "
            "running; wait for it to finish (serial protocol) instead of stacking loads."
        )


def run_one_generation(model, texts, num_frames, steps, pad_mask, first_heading, cfg_weight, capture):
    """One full generation; when capture is True, records denoising_step args (the spy)."""
    records = []
    if capture:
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
            cfg_weight=cfg_weight,
            progress_bar=lambda it: it,
        )
    if capture:
        del model.denoising_step
    return records, time.time() - t0


def rebuild_wrapper_feeds(model, records, cfg_weight):
    """Assemble exact wrapper inputs per step (t_map reconstruction like the prior script)."""
    num_denoising_steps_arg = records[0][16]
    _, map_tensor = model.diffusion.space_timesteps(int(num_denoising_steps_arg[0]))
    feeds = []
    for rec in records:
        if isinstance(cfg_weight, (tuple, list)):
            w_text, w_cstr = cfg_weight
        else:
            w_text, w_cstr = cfg_weight, 0.0
        feeds.append({
            "cfg_weight_text": torch.tensor([w_text], dtype=torch.float32),
            "cfg_weight_cstr": torch.tensor([w_cstr], dtype=torch.float32),
            "x": rec[0], "history_len": rec[1], "generation_len": rec[2], "future_len": rec[3],
            "history_mask": rec[4], "generation_mask": rec[5], "future_mask": rec[6],
            "history_token_mask": rec[7], "generation_token_mask": rec[8], "future_token_mask": rec[9],
            "text_feat": rec[10], "text_pad_mask": rec[11],
            "timesteps": map_tensor[rec[12]], "first_heading_angle": rec[13],
            "motion_mask": rec[14], "observed_motion": rec[15],
        })
    return feeds


def assert_loop_invariant(feeds):
    keys = ("history_len", "generation_len", "future_len",
            "history_mask", "generation_mask", "future_mask",
            "history_token_mask", "generation_token_mask", "future_token_mask",
            "text_feat", "text_pad_mask", "first_heading_angle")
    for f in feeds[1:]:
        for key in keys:
            assert torch.equal(feeds[0][key], f[key]), f"{key} differs between steps"
        if f["motion_mask"] is not None or f["observed_motion"] is not None:
            raise SystemExit("expected motion_mask/observed_motion=None in this workload")


# ────────────────────────────── subcommand: calibrate ──────────────────────────────


def cmd_calibrate(args):
    torch.set_num_threads(8)
    assert_board_headroom(2.5)  # calibration is torch-only, lighter than quantize/gate
    model, resolved = load_ardy_model(args)

    fps = model.motion_rep.fps
    num_frames = int(args.duration * fps)
    steps = int(model.diffusion.num_base_steps)
    print(f"fps={fps} frames={num_frames} denoising_steps={steps}")

    sites = attach_all_captures(model.denoiser)
    print(f"capture sites: {len(sites)} (Linear inputs + qkv inputs)")

    texts = [args.prompt]
    lengths = torch.tensor([num_frames] * len(texts))
    from ardy.motion_rep.tools import length_to_mask

    pad_mask = length_to_mask(lengths)
    first_heading = torch.zeros(len(texts))

    out_dir = os.path.expanduser(args.out_dir)
    feeds_dir = os.path.join(out_dir, "calib_feeds")
    os.makedirs(feeds_dir, exist_ok=True)
    for stale in glob.glob(os.path.join(feeds_dir, "s*_step*.npz")):
        os.remove(stale)  # keep the replay set exactly = this run's seeds

    seeds = [int(s) for s in args.seeds.split(",")]
    all_meta = []
    for seed in seeds:
        seed_everything_local(seed)
        records, dt = run_one_generation(
            model, texts, num_frames, steps, pad_mask, first_heading, args.cfg_weight, capture=True
        )
        assert len(records) == steps, f"expected {steps} steps, got {len(records)}"
        feeds = rebuild_wrapper_feeds(model, records, args.cfg_weight)
        assert_loop_invariant(feeds)
        for i, feed in enumerate(feeds):
            path = os.path.join(feeds_dir, f"s{seed}_step{i:02d}.npz")
            arrays = {k: v.numpy() for k, v in feed.items() if v is not None}
            np.savez(path, **arrays)
        xs = np.stack([f["x"].numpy() for f in feeds])
        all_meta.append({
            "seed": seed, "gen_seconds": round(dt, 2),
            "x_absmax_per_step": [float(np.abs(xs[i]).max()) for i in range(steps)],
            "x_channel_absmax": np.amax(np.abs(xs), axis=(0, 1)).tolist(),
        })
        print(f"seed {seed}: gen {dt:.2f}s, feeds written ({steps} steps), x absmax per step "
              f"{['%.2f' % v for v in all_meta[-1]['x_absmax_per_step']]}", flush=True)

    # per-seed t Maps for the record
    stats = {
        "model": resolved,
        "duration": args.duration,
        "num_frames": num_frames,
        "denoising_steps": steps,
        "cfg_weight": args.cfg_weight,
        "seeds": seeds,
        "prompt": args.prompt,
        "feeds_dir": feeds_dir,
        "num_feeds": len(seeds) * steps,
        "sites": {name: site.summary() for name, site in sites.items()},
        "per_seed": all_meta,
    }
    stats_path = os.path.join(out_dir, "calib_stats.json")
    with open(stats_path, "w") as f:
        json.dump(stats, f, indent=2)
    # full per-channel absmax vectors + percentile ranges (needed for fold / overrides)
    np.savez(
        os.path.join(out_dir, "calib_channel_absmax.npz"),
        **{name: site.channel_absmax for name, site in sites.items()},
    )
    percentiles = {
        name: {
            "p999": site.percentile_range(0.999),
            "p9999": site.percentile_range(0.9999),
            "elements": site.elements,
        }
        for name, site in sites.items()
    }
    with open(os.path.join(out_dir, "calib_percentiles.json"), "w") as f:
        json.dump(percentiles, f, indent=2)

    print(f"\n── top outlier sites (channel max / median) ──")
    ranking = sorted(
        ((name, s["channel_max_over_median"], s["tensor_absmax"]) for name, s in stats["sites"].items()),
        key=lambda t: -(t[1] if t[1] is not None else 0),
    )
    for name, ratio, absmax in ranking[:15]:
        print(f"  {name:70s} max/med={ratio:8.1f}  absmax={absmax:8.3f}")
    print(f"\nstats -> {stats_path}")


# ────────────────────────────── subcommand: quantize ──────────────────────────────


class FeedNpzReader:
    """CalibrationDataReader replaying the captured per-step wrapper feeds.

    Feed keys are filtered to the quantized graph's actual inputs: constant folding
    bakes out some exported inputs (text_pad_mask, future_len, ...), and ORT rejects
    feeds that name inputs the session does not have.
    """

    def __init__(self, feeds_dir: str, graph_input_names, limit: int | None = None):
        self.keys = set(graph_input_names)
        paths = sorted(os.listdir(feeds_dir))
        self.paths = [os.path.join(feeds_dir, p) for p in paths if p.endswith(".npz")]
        if limit:
            self.paths = self.paths[:limit]
        self._it = iter(self.paths)

    def rewind(self):
        self._it = iter(self.paths)

    def get_next(self):
        path = next(self._it, None)
        if path is None:
            return None
        with np.load(path) as z:
            return {k: z[k] for k in z.files if k in self.keys}


def load_feed_tensors(path: str) -> dict:
    with np.load(path) as z:
        return {k: torch.from_numpy(np.asarray(z[k])) for k in z.files}


def weight_sig(w: np.ndarray) -> tuple:
    """Collision-resistant signature of a weight initializer (shape + sample values)."""
    f = np.ascontiguousarray(w, dtype=np.float32).ravel()
    return (tuple(w.shape), tuple(np.round(f[:3], 6).tolist()), float(np.round(f[-1], 6)))


def collect_site_weights(denoiser: nn.Module) -> dict:
    """Effective (post-fold) weight of every fold site, keyed by site name."""
    out = {}
    for name, mod in denoiser.named_modules():
        if isinstance(mod, nn.Linear):
            out[name] = mod.weight.detach().cpu().numpy()
        elif mod.__class__.__name__ == "SDPATransformerEncoderLayer":
            out[f"{name}.qkv"] = mod.self_attn.in_proj_weight.detach().cpu().numpy()
    return out


def cmd_quantize(args):
    torch.set_num_threads(8)
    assert_board_headroom(2.5)  # not a timed run; abort rule is <1GiB mid-run
    model, resolved = load_ardy_model(args)

    out_dir = os.path.expanduser(args.out_dir)
    stats_path = os.path.join(out_dir, "calib_stats.json")
    absmax_path = os.path.join(out_dir, "calib_channel_absmax.npz")
    feeds_dir = os.path.join(out_dir, "calib_feeds")
    with open(stats_path) as f:
        calib = json.load(f)
    absmax = dict(np.load(absmax_path))
    steps = calib["denoising_steps"]

    num_frames = int(calib["num_frames"])
    print(f"model={resolved} frames={num_frames} steps={steps} feeds_dir={feeds_dir}")

    # ── failure-map context: worst calibration outlier sites ──
    ranking = sorted(
        (
            (name, s["channel_max_over_median"], s["tensor_absmax"])
            for name, s in calib["sites"].items()
        ),
        key=lambda t: -(t[1] if t[1] is not None else 0),
    )
    print("\n── calibration outlier ranking (top 10) ──")
    for name, ratio, absmax_v in ranking[:10]:
        print(f"  {name:70s} max/med={ratio:8.1f}  absmax={absmax_v:8.3f}")

    # ── optional SmoothQuant-lite fold (and/or 2D-Gemm export flattening) ──
    fold_info = {}
    lin_sites = {}
    for name, mod in model.denoiser.named_modules():
        if isinstance(mod, nn.Linear):
            lin_sites[name] = mod
    if not args.no_fold:
        site_scales = {}
        for name, mod in lin_sites.items():
            if name not in absmax:
                print(f"  (no calib stats for {name}; skipping fold)")
                continue
            s = compute_fold_scale(absmax[name], mod.weight.detach().cpu().numpy(), args.alpha, args.clamp)
            site_scales[name] = s
            fold_linear_module(mod, torch.from_numpy(s))
        for mod_name, mod in model.denoiser.named_modules():
            if mod.__class__.__name__ == "SDPATransformerEncoderLayer":
                key = f"{mod_name}.qkv"
                if key not in absmax:
                    continue
                w = mod.self_attn.in_proj_weight.detach().cpu().numpy()
                s = compute_fold_scale(absmax[key], w, args.alpha, args.clamp)
                site_scales[key] = s
                fold_sa_block(mod, torch.from_numpy(s), fp32_attention=args.fp32_attention)
        fold_info = {
            name: {
                "dim": int(s.shape[0]),
                "s_median": float(np.median(s)),
                "s_min": float(s.min()),
                "s_max": float(s.max()),
                "s_max_over_median": float(s.max() / np.median(s)),
            }
            for name, s in site_scales.items()
        }
        print(f"folded {len(site_scales)} sites (alpha={args.alpha}, clamp={args.clamp})")
    else:
        for mod in lin_sites.values():
            flatten_linear_forward(mod)
        for mod_name, mod in model.denoiser.named_modules():
            if mod.__class__.__name__ == "SDPATransformerEncoderLayer":
                fold_sa_block(mod, None, fp32_attention=args.fp32_attention)
        print("no fold; 2D-Gemm flattening applied for export")

    # ── rebuild reference step inputs (calibration seed) from captured feeds ──
    calib_seed = calib["seeds"][0]
    feed_tensors = [load_feed_tensors(os.path.join(feeds_dir, f"s{calib_seed}_step{i:02d}.npz")) for i in range(steps)]
    input_names = [n for n in WRAPPER_ARG_ORDER if feed_tensors[0].get(n) is not None]
    print(f"graph input names ({len(input_names)}): {input_names}")

    # ── fold sanity check in torch: folded wrapper stays mathematically exact ──
    if not args.no_fold:
        mod_probe = None
        for name, mod in model.denoiser.named_modules():
            if isinstance(mod, nn.Linear) and getattr(mod, "_sq_s", None) is not None:
                mod_probe = (mod, name)
                break
        if mod_probe is not None:
            mod, name = mod_probe
            xq = torch.randn(4, 7, mod.in_features)
            y_fold = mod(xq)
            # exact reference: undo the fold analytically (W' / s = W)
            w_orig = mod.weight.detach() / mod._sq_s[None, :]
            y_exact = F.linear(xq, w_orig, mod.bias)
            err = (y_fold - y_exact).abs().max().item()
            print(f"fold exactness probe on {name}: max|delta| = {err:.3e}")
            assert err < 1e-4, "fold changed the function - aborting"

    # ── export folded fp32 ONNX ──
    from export_onnx import _onnx_export_mode

    fp32_path = os.path.join(out_dir, args.fp32_name)
    # the wrapper's forward requires all 18 positional args; None motion_mask/
    # observed_motion are traced out of the graph exactly like the prior export.
    export_args = tuple(feed_tensors[0].get(n) for n in WRAPPER_ARG_ORDER)
    input_names_export = list(WRAPPER_ARG_ORDER)
    print(f"exporting folded fp32 ONNX (opset {args.opset}) -> {fp32_path}", flush=True)
    t0 = time.time()
    with _onnx_export_mode(), torch.no_grad():
        torch.onnx.export(
            model.denoiser,
            export_args,
            fp32_path,
            input_names=input_names_export,
            output_names=["output"],
            dynamic_axes=None,
            opset_version=args.opset,
            do_constant_folding=True,
            dynamo=False,
        )
    print(f"export done in {time.time() - t0:.1f}s, size={os.path.getsize(fp32_path) / 1e6:.0f}MB")

    # ── ORT sessions + full-loop step-level parity BEFORE quantization ──
    import onnxruntime as ort

    def make_sess(path):
        so = ort.SessionOptions()
        so.intra_op_num_threads = 8
        so.inter_op_num_threads = 1
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        return ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])

    def run_ort(sess, tensors):
        sess_names = {i.name for i in sess.get_inputs()}
        missing = sess_names - set(tensors)
        assert not missing, f"session wants inputs we did not capture: {missing}"
        feed = {n: tensors[n].numpy() for n in sess_names}
        return sess.run(None, feed)[0]

    sess_fp32 = make_sess(fp32_path)

    # torch reference over the whole loop (folded graph in torch)
    torch_refs, fp32_outs = [], []
    sess_in_names = {i.name for i in sess_fp32.get_inputs()}
    # constant folding may bake out some inputs (e.g. text_pad_mask with
    # use_text_mask=false); every session input must be among the captured feeds.
    assert sess_in_names <= set(feed_tensors[0]), (
        f"graph inputs {sorted(sess_in_names)} not covered by captured feeds "
        f"{sorted(feed_tensors[0])}"
    )
    input_names = [n for n in WRAPPER_ARG_ORDER if n in sess_in_names]
    print(f"graph inputs after folding ({len(input_names)}): {input_names}")
    with torch.no_grad():
        for tensors in feed_tensors:
            torch_refs.append(model.denoiser(*[tensors.get(n) for n in WRAPPER_ARG_ORDER]).numpy())
            fp32_outs.append(run_ort(sess_fp32, tensors))
    torch_refs = np.stack(torch_refs)
    fp32_outs = np.stack(fp32_outs)
    per_step_cos = [
        float(
            np.dot(torch_refs[i].ravel(), fp32_outs[i].ravel())
            / (np.linalg.norm(torch_refs[i]) * np.linalg.norm(fp32_outs[i]) + 1e-30)
        )
        for i in range(steps)
    ]
    print(f"folded-graph parity: torch vs ORT fp32 cosine min={min(per_step_cos):.9f} "
          f"maxabs={np.abs(torch_refs - fp32_outs).max():.3e}")
    del sess_fp32  # free ~700MB before the quantizer loads the model again

    # ── map constant-B MatMul/Gemm nodes to capture sites (weight signatures) ──
    import onnx
    from onnx import numpy_helper

    sig2site = {weight_sig(w): name for name, w in collect_site_weights(model.denoiser).items()}
    fm = onnx.load(fp32_path)
    graph_input_names = [i.name for i in fm.graph.input]
    fm_inits = {i.name: numpy_helper.to_array(i) for i in fm.graph.initializer}
    node_site = {}
    const_matmul_nodes = []
    for n in fm.graph.node:
        if n.op_type in ("Gemm", "MatMul") and n.input[1] in fm_inits:
            const_matmul_nodes.append(n.name)
            w = fm_inits[n.input[1]]
            # torch exports nn.Linear(3D input) as MatMul with the weight TRANSPOSED
            site = sig2site.get(weight_sig(w)) or sig2site.get(weight_sig(w.T))
            if site:
                node_site[n.name] = site
    del fm, fm_inits
    print(f"constant-weight MatMul/Gemm nodes: {len(const_matmul_nodes)}, "
          f"matched to sites: {len(node_site)}")

    # ── optional mixed-precision exclusion (task step 5) ──
    nodes_to_exclude = []
    nodes_to_quantize = None
    if args.include_only_sites:
        pat_in = re.compile(args.include_only_sites)
        nodes_to_quantize = [n for n, s in node_site.items() if pat_in.search(s)]
        print(f"include-only regex {args.include_only_sites!r} -> quantize {len(nodes_to_quantize)} "
              f"of {len(node_site)} nodes; the rest stay fp32: {sorted(set(node_site) - set(nodes_to_quantize))[:6]} ...")
    elif args.exclude_sites:
        pat = re.compile(args.exclude_sites)
        nodes_to_exclude = [n for n, s in node_site.items() if pat.search(s)]
        print(f"exclude-sites regex {args.exclude_sites!r} -> {len(nodes_to_exclude)} nodes kept fp32: "
              f"{nodes_to_exclude}")

    # free the torch model + fold buffers before the memory-hungry quantizer runs
    del model
    gc.collect()
    print(f"torch model freed; MemAvailable now {mem_available_gib():.1f} GiB", flush=True)

    # ── quantize_static with calibrated ranges ──
    from onnxruntime.quantization import (
        CalibrationMethod,
        QuantFormat,
        QuantType,
        quantize_static,
    )

    act_type = QuantType.QUInt8 if args.act == "uint8" else QuantType.QInt8
    wtype = QuantType.QInt8
    int8_path = os.path.join(out_dir, args.suffix)
    reader = FeedNpzReader(feeds_dir, graph_input_names, limit=args.limit_feeds)
    print(
        f"quantize_static(QDQ, act={args.act}, w=int8, per_channel={not args.w_per_tensor}, "
        f"calib=minmax, feeds={len(reader.paths)}) -> {int8_path}",
        flush=True,
    )
    extra = {"WeightSymmetric": True, "ActivationSymmetric": False}
    if not args.include_output_qdq:
        # QDQ quantizer by default also quantizes MatMul/Gemm OUTPUTS (e.g. attention
        # scores with huge dynamic range -> per-tensor u8 step in the thousands ->
        # garbage softmax).  Keeping matmul outputs fp32 removes that failure mode
        # and the extra requant ops.
        extra["OpTypesToExcludeOutputQuantization"] = ["MatMul", "Gemm"]

    # ── calibrated percentile activation ranges (task option: percentile 99.9%) ──
    if args.act_percentile is not None and not args.no_fold:
        pct_path = os.path.join(out_dir, "calib_percentiles.json")
        with open(pct_path) as f:
            pct = json.load(f)
        import onnx as _onnx
        fmg = _onnx.load(fp32_path)
        overrides = {}
        missing_pct = 0
        for node_name, site in node_site.items():
            node = next((n for n in fmg.graph.node if n.name == node_name), None)
            if node is None:
                continue
            act_tensor = node.input[0]
            entry = pct.get(site)
            if entry is None:
                missing_pct += 1
                continue
            rmin, rmax = entry[args.act_percentile]
            if rmax <= 0 and rmin >= 0:
                continue  # dead tensor (e.g. stubbed text): leave minmax fallback
            # ORT's compute_scale_zp expects numpy scalars (accesses .dtype)
            overrides[act_tensor] = [{"rmin": np.float32(rmin), "rmax": np.float32(rmax)}]
        if overrides:
            extra["TensorQuantOverrides"] = overrides
        print(f"percentile({args.act_percentile}) overrides for {len(overrides)} activation tensors "
              f"({missing_pct} sites without stats skipped)")
        del fmg

    print(f"quantize extra_options keys: {sorted(extra)}")
    if os.environ.get("SQ_DEBUG"):
        # temporary: attribute float-vs-numpy failures to a tensor
        import onnxruntime.quantization.qdq_quantizer as _qdq

        _orig_cqp = _qdq.QDQQuantizer.calc_quant_params

        def _dbg_cqp(self, td, quant_overrides):
            try:
                return _orig_cqp(self, td, quant_overrides)
            except AttributeError:
                print("DEBUG failing tensor overrides:",
                      {k: (repr(v), type(v).__name__) for k, v in quant_overrides.items()},
                      "range_value:", repr(getattr(td, "lowest", None)), repr(getattr(td, "highest", None)),
                      flush=True)
                raise

        _qdq.QDQQuantizer.calc_quant_params = _dbg_cqp
    t0 = time.time()
    quantize_static(
        fp32_path,
        int8_path,
        reader,
        quant_format=QuantFormat.QDQ,
        op_types_to_quantize=["MatMul", "Gemm"],
        per_channel=not args.w_per_tensor,
        reduce_range=False,
        activation_type=act_type,
        weight_type=wtype,
        nodes_to_quantize=nodes_to_quantize,
        nodes_to_exclude=nodes_to_exclude,
        calibrate_method=CalibrationMethod.MinMax,
        extra_options=extra,
    )
    print(f"quantize done in {time.time() - t0:.1f}s, size={os.path.getsize(int8_path) / 1e6:.0f}MB")

    # ── per-node scale dump + coverage map ──
    qm = onnx.load(int8_path)
    q_stats = []
    for node in qm.graph.node:
        if node.op_type == "QuantizeLinear":
            scale = zp = None
            for init in qm.graph.initializer:
                if init.name == node.input[1]:
                    scale = float(numpy_helper.to_array(init))
                if init.name == node.input[2]:
                    zp = float(numpy_helper.to_array(init))
            q_stats.append({"node": node.name, "tensor": node.input[0], "scale": scale, "zero_point": zp})
    gemm_nodes = [n for n in qm.graph.node if n.op_type in ("MatMul", "Gemm", "QGemm", "QLinearMatMul", "MatMulInteger")]
    report = {
        "model": resolved,
        "fold": fold_info,
        "alpha": args.alpha if not args.no_fold else None,
        "act": args.act,
        "per_channel_weights": not args.w_per_tensor,
        "act_percentile": args.act_percentile,
        "fp32_attention": bool(args.fp32_attention),
        "include_output_qdq": bool(args.include_output_qdq),
        "excluded_sites_regex": args.exclude_sites,
        "include_only_sites_regex": args.include_only_sites,
        "nodes_kept_fp32": nodes_to_exclude,
        "node_to_site_map": node_site,
        "num_quantize_linear": len(q_stats),
        "scales": q_stats,
        "num_matmul_like_nodes": len(gemm_nodes),
        "folded_graph_parity_torch_vs_ortfp": {
            "min_cosine": min(per_step_cos),
            "max_abs": float(np.abs(torch_refs - fp32_outs).max()),
        },
    }
    with open(os.path.join(out_dir, "quant_scales.json"), "w") as f:
        json.dump(report, f, indent=2)

    # ── full-loop int8 parity ──
    sess_q = make_sess(int8_path)
    q_outs = np.stack([run_ort(sess_q, t) for t in feed_tensors])
    per_step_cos_q = [
        float(
            np.dot(torch_refs[i].ravel(), q_outs[i].ravel())
            / (np.linalg.norm(torch_refs[i]) * np.linalg.norm(q_outs[i]) + 1e-30)
        )
        for i in range(steps)
    ]
    per_step_max = np.abs(torch_refs - q_outs).reshape(steps, -1).max(axis=1)
    print("\n── int8 full-loop step parity (seed {} all {} steps) ──".format(calib_seed, steps))
    for i in range(steps):
        print(f"  step {i}: cosine={per_step_cos_q[i]:.6f} maxabs={per_step_max[i]:.4f}")
    print(
        f"SUMMARY int8-vs-torch: min_cosine={min(per_step_cos_q):.6f} "
        f"mean_cosine={np.mean(per_step_cos_q):.6f} max_abs={per_step_max.max():.4f}"
    )
    report["int8_full_loop_parity"] = {
        "per_step_cosine": per_step_cos_q,
        "per_step_max_abs": per_step_max.tolist(),
        "min_cosine": min(per_step_cos_q),
        "max_abs": float(per_step_max.max()),
    }
    with open(os.path.join(out_dir, "quant_scales.json"), "w") as f:
        json.dump(report, f, indent=2)
    print(f"quant report -> {os.path.join(out_dir, 'quant_scales.json')}")


# ────────────────────────────── CLI ──────────────────────────────


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)

    pc = sub.add_parser("calibrate", help="capture feeds + per-channel activation ranges")
    pc.add_argument("--model", required=True)
    pc.add_argument("--checkpoints-dir", default=None)
    pc.add_argument("--prompt", default="benchmark stub prompt")
    pc.add_argument("--duration", type=float, default=2.0)
    pc.add_argument("--seeds", default="1234,7,99,2025,555,777,31337,424242")
    pc.add_argument("--cfg-weight", type=float, default=2.0)
    pc.add_argument("--out-dir", default=None)

    pq = sub.add_parser("quantize", help="fold + static-quantize with calibrated ranges")
    pq.add_argument("--model", required=True)
    pq.add_argument("--checkpoints-dir", default=None)
    pq.add_argument("--out-dir", default=None)
    pq.add_argument("--opset", type=int, default=17)
    pq.add_argument("--no-fold", action="store_true", help="skip SmoothQuant-lite folding")
    pq.add_argument("--alpha", type=float, default=0.5, help="SmoothQuant alpha")
    pq.add_argument("--clamp", type=float, default=64.0, help="clamp fold scale to +-clamp * median")
    pq.add_argument("--act", choices=("uint8", "int8"), default="uint8")
    pq.add_argument("--w-per-tensor", action="store_true", help="per-tensor weight quantization")
    pq.add_argument("--exclude-sites", default=None,
                    help="regex on site qualified names; matched Gemm/MatMul stay fp32 "
                         "(mixed precision, e.g. 'root_model.output_linear|time_embed')")
    pq.add_argument("--include-only-sites", default=None,
                    help="regex on site qualified names; ONLY matched Gemm/MatMul are "
                         "quantized (whitelist, e.g. 'linear1|linear2|qkv' for FF+attention)")
    pq.add_argument("--include-output-qdq", action="store_true",
                    help="keep ORT's default output-activation QDQ on MatMul/Gemm "
                         "(off by default: attention-score output QDQ was catastrophic)")
    pq.add_argument("--act-percentile", default=None, choices=("p999", "p9999"),
                    help="use calibrated percentile activation ranges (TensorQuantOverrides "
                         "rmin/rmax) instead of min-max")
    pq.add_argument("--fp32-attention", action="store_true", default=True,
                    help="keep the SDPA q@k / attn@v matmuls fp32 (blocks ORT's dynamic "
                         "int8 attention fusion with a 1e-7-relative division)")
    pq.add_argument("--limit-feeds", type=int, default=None)
    pq.add_argument("--fp32-name", default="denoiser_fp32_folded.onnx")
    pq.add_argument("--suffix", default="denoiser_int8static.onnx")
    return p.parse_args()


def main():
    args = parse_args()
    args.out_dir = args.out_dir or os.path.expanduser(f"~/ort_trial_calib/{args.model}")
    os.makedirs(args.out_dir, exist_ok=True)
    if args.cmd == "calibrate":
        cmd_calibrate(args)
    else:
        cmd_quantize(args)


if __name__ == "__main__":
    main()
