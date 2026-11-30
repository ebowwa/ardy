#!/usr/bin/env python
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Contact-channel-aware attribution for the calibrated int8 denoiser trial.

Context: V9 (SmoothQuant-lite alpha=0.8, int8 on qkv|linear1|linear2 only) passes the
strict gate on seeds 1234/2025 but fails foot_contact_agreement on 7 (0.9375) and
99 (0.7875). fc is a hard threshold (foot speed < 0.10 m/s AND foot height < 0.15 m,
computed from FK'd global positions), so flips happen where margins are near zero and
any distributed latent perturbation can push a frame across.

Subcommands
  delta        Per-(site, output-channel) quantization perturbation from ONNX.
               Runs the 80 spy-captured per-step wrapper feeds through the folded
               fp32 graph and each variant, accumulating the EXACT per-channel
               mean|fp32 - variant| per quantized site (48) plus the final-output
               per-channel mean|delta|. Variants:
                 v9 = the shipped V9 int8 graph (int8 weights + u8 calibrated acts)
                 wo = weight-error-only  (V9 dequantized weights, fp32 activations)
                 ao = activation-error-only (V9 calibrated u8 Q/DQ on site inputs,
                      fp32 weights) — wo/ao are built in memory, never written to disk.
  sensitivity  torch autograd contact-margin sensitivity. Rebuilds the folded V9
               graph in torch, hooks the 48 quantized sites' outputs, replays the
               last denoising steps of every calibration seed (grad enabled) and
               backprops a foot-contact margin-proximity loss to every site channel.
  select       risk[c] = mean|delta[c]| * grad[c]; picks the top contact-risk
               channels per site and writes the selection JSON consumed by
               export_denoiser_ort_contactaware.py.

Everything is read-only wrt the checkpoints; diagnostics are written to --out-dir.
"""

import argparse
import gc
import json
import os
import re
import sys

import numpy as np
import torch
import torch.nn as nn

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, os.path.join(REPO_ROOT, "scripts"))
sys.path.insert(0, os.path.join(REPO_ROOT, "scripts", "experiments"))

QUANT_SITE_REGEX = r"qkv|linear1|linear2"
VEL_THRES = 0.10   # m/s   (foot_detect_from_pos_and_vel args in ardy_motionrep)
HEIGHT_THRES = 0.15  # m
MARGIN_EPS = 0.05  # proximity-loss softening (normalized margin units)


def default_evidence(model):
    return os.path.expanduser(f"~/ort_trial_calib/{model}")


def mem_available_gib() -> float:
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 1024 / 1024
    return 0.0


def assert_headroom(min_gib: float, grace_mb: int = 150) -> None:
    """Backstop check; the chain's own MiB-level gate is primary, so allow a grace band
    to avoid a rounding race between the two checks."""
    avail = mem_available_gib()
    print(f"MemAvailable: {avail:.1f} GiB (required >= {min_gib:.1f} minus {grace_mb}MB grace)", flush=True)
    if avail * 1024 < min_gib * 1024 - grace_mb:
        raise SystemExit(f"board RAM headroom {avail:.1f} GiB < {min_gib:.1f} GiB — wait (serial protocol).")


def load_quant_report(evidence_dir):
    with open(os.path.join(evidence_dir, "quant_scales.json")) as f:
        return json.load(f)


def load_calib_stats(evidence_dir):
    with open(os.path.join(evidence_dir, "calib_stats.json")) as f:
        return json.load(f)


def quantized_nodes(report, regex=QUANT_SITE_REGEX):
    pat = re.compile(regex)
    return {node: site for node, site in report["node_to_site_map"].items() if pat.search(site)}


# ────────────────────────────── ONNX helpers ──────────────────────────────


def _find_producer(model, tensor_name):
    for n in model.graph.node:
        if tensor_name in n.output:
            return n
    return None


def _find_nodes_by_output(model):
    idx = {}
    for i, n in enumerate(model.graph.node):
        for o in n.output:
            idx[o] = i
    return idx


def _init_array(model, name):
    from onnx import numpy_helper

    for i in model.graph.initializer:
        if i.name == name:
            return numpy_helper.to_array(i)
    return None


def _set_initializer(model, name, array):
    from onnx import numpy_helper

    for i in model.graph.initializer:
        if i.name == name:
            i.CopyFrom(numpy_helper.from_array(array, name))
            return
    model.graph.initializer.append(numpy_helper.from_array(array, name))


def _add_graph_outputs(model, names):
    """Append fp32 graph outputs for internal tensor names (dims left unknown)."""
    from onnx import TensorProto, helper

    existing = {o.name for o in model.graph.output}
    for name in names:
        if name in existing:
            continue
        model.graph.output.append(helper.make_tensor_value_info(name, TensorProto.FLOAT, None))


def _make_const(model, name, array):
    from onnx import TensorProto, helper, numpy_helper

    model.graph.initializer.append(numpy_helper.from_array(array, name))
    return name


def _site_weight_dq(int8_model, node_name):
    """Dequantized per-channel weight of a quantized site (layout preserved)."""
    node = next(n for n in int8_model.graph.node if n.name == node_name)
    w_name = node.input[1]
    dq = _find_producer(int8_model, w_name)
    assert dq is not None and dq.op_type == "DequantizeLinear", f"weight of {node_name} not DQ output"
    q = _init_array(int8_model, dq.input[0]).astype(np.float32)
    scale = _init_array(int8_model, dq.input[1]).astype(np.float32)
    zp = _init_array(int8_model, dq.input[2]).astype(np.float32) if len(dq.input) > 2 else np.zeros(1)
    axis = 1
    for a in dq.attribute:
        if a.name == "axis":
            axis = a.i
    if axis == 0:  # [N, K] rows = output channels
        w_dq = (q - zp.reshape(-1, 1)) * scale.reshape(-1, 1)
    else:  # [K, N] cols = output channels
        w_dq = (q - zp.reshape(1, -1)) * scale.reshape(1, -1)
    return w_dq


# DequantizeLinear is walkable: DQ.input[0] is the Q's output (quantized domain),
# so DQ -> Q is one step up. Weight DQs are never on the activation-side walk.
VALUE_PRESERVING_OPS = {"Reshape", "Transpose", "Squeeze", "Unsqueeze", "Flatten", "Identity",
                        "DequantizeLinear"}


def _site_act_qdq(int8_model, node_name):
    """(scale, zp) of V9's calibrated QuantizeLinear feeding this site.

    ORT may insert the Q *above* value-preserving ops (e.g. before the Reshape that
    feeds the qkv Gemm). Walk up through those ops to find it; the values at the
    Gemm's own input are identical, so quantizing there with these scale/zp
    replicates V9's activation numerics exactly.
    """
    by_out = _find_nodes_by_output(int8_model)
    node = next(n for n in int8_model.graph.node if n.name == node_name)
    t = node.input[0]
    q = None
    for _ in range(8):
        producer = int8_model.graph.node[by_out[t]]
        if producer.op_type == "QuantizeLinear":
            q = producer
            break
        if producer.op_type in VALUE_PRESERVING_OPS and producer.input:
            t = producer.input[0]
            continue
        break
    assert q is not None, f"no QuantizeLinear found upstream of {node_name} (t={t})"
    scale = _init_array(int8_model, q.input[1]).astype(np.float32)
    zp = _init_array(int8_model, q.input[2]).astype(np.float32)
    return scale, zp


_V9_PROTO = {}


def _v9_proto(evidence_dir):
    import onnx

    if "m" not in _V9_PROTO:
        _V9_PROTO["m"] = onnx.load(os.path.join(evidence_dir, "denoiser_int8static_u8a8_v9_a08.onnx"))
    return _V9_PROTO["m"]


def build_variant_model(evidence_dir, report, mode):
    """Return an instrumented ModelProto: fp32 | v9 | wo | ao with site outputs exposed."""
    import onnx
    from onnx import helper

    quant = quantized_nodes(report)
    if mode == "v9":
        model = _v9_proto(evidence_dir)
    else:
        model = onnx.load(os.path.join(evidence_dir, "denoiser_fp32_folded.onnx"))

    if mode == "wo":
        for node_name in quant:
            w_dq = _site_weight_dq(_v9_proto(evidence_dir), node_name)
            node = next(n for n in model.graph.node if n.name == node_name)
            _set_initializer(model, node.input[1], w_dq)
    elif mode == "ao":
        v9 = _v9_proto(evidence_dir)
        for node_name in quant:
            scale, zp = _site_act_qdq(v9, node_name)
            node = next(n for n in model.graph.node if n.name == node_name)
            t_in = node.input[0]  # insert at the fp32 Gemm's own input (same values as V9's Q input)
            s_name = _make_const(model, f"{node_name}/ca_s", scale)
            z_name = _make_const(model, f"{node_name}/ca_z", zp.astype(np.uint8))
            t_q = f"{node_name}/ca_q"
            t_dq = f"{node_name}/ca_dq"
            model.graph.node.extend([
                helper.make_node("QuantizeLinear", [t_in, s_name, z_name], [t_q], name=f"{node_name}/ca_Q"),
                helper.make_node("DequantizeLinear", [t_q, s_name, z_name], [t_dq], name=f"{node_name}/ca_DQ"),
            ])
            node.input[0] = t_dq

    site_outs = []
    for node_name, site in quant.items():
        node = next(n for n in model.graph.node if n.name == node_name)
        assert node.op_type in ("Gemm", "MatMul"), f"{node_name} is {node.op_type}"
        site_outs.append((node_name, site, node.output[0]))
    _add_graph_outputs(model, [o for _, _, o in site_outs])
    final_name = model.graph.output[0].name
    return model, site_outs, final_name


def make_session(model_bytes):
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.intra_op_num_threads = 8
    so.inter_op_num_threads = 1
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    # BASIC keeps the QDQ graph unfused so instrumented node outputs are real tensors
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    return ort.InferenceSession(model_bytes, so, providers=["CPUExecutionProvider"])


# ────────────────────────────── Part A: delta ──────────────────────────────


def cmd_delta(args):
    assert_headroom(2.2)  # single-session phases; ~1.3 GiB peak footprint
    evidence_dir = args.evidence_dir or default_evidence(args.model)
    report = load_quant_report(evidence_dir)
    stats = load_calib_stats(evidence_dir)
    quant = quantized_nodes(report)
    print(f"quantized sites: {len(quant)}  steps={stats['denoising_steps']} seeds={stats['seeds']}")

    feeds_dir = os.path.join(evidence_dir, "calib_feeds")
    feeds = sorted(p for p in os.listdir(feeds_dir) if p.endswith(".npz"))
    print(f"feeds: {len(feeds)}")

    out_dir = os.path.expanduser(args.out_dir)
    os.makedirs(out_dir, exist_ok=True)
    dump_path = os.path.join(out_dir, "fp32_site_dump.npz")

    import onnx

    def phase_session(mode):
        """Build variant proto -> temp file on disk -> session from path (no big bytes copy)."""
        model, site_outs_m, final_name_m = build_variant_model(evidence_dir, report, mode)
        tmp = os.path.join(out_dir, f"_tmp_{mode}.onnx")
        onnx.save(model, tmp)
        del model
        gc.collect()
        sess = make_session(tmp)
        os.remove(tmp)
        return sess, site_outs_m, final_name_m

    # pass 0 (single session): dump fp32 site outputs + final outputs, then free it.
    if not os.path.exists(dump_path):
        ref_sess, site_outs, final_name = phase_session("fp32")
        ref_inputs = {i.name for i in ref_sess.get_inputs()}
        out_names = [o for _, _, o in site_outs]
        members = {name: [] for name, _, _ in site_outs}
        finals = []
        for fi, fname in enumerate(feeds):
            with np.load(os.path.join(feeds_dir, fname)) as z:
                feed = {k: z[k] for k in z.files if k in ref_inputs}
            outs = ref_sess.run(out_names + [final_name], feed)
            for (name, _, _), o in zip(site_outs, outs[:-1]):
                members[name].append(o.reshape(-1, o.shape[-1]).astype(np.float32))
            finals.append(outs[-1].astype(np.float32))
            if fi % 20 == 0:
                print(f"  [fp32 dump] feed {fi + 1}/{len(feeds)}", flush=True)
        dump = {f"site::{name}": np.stack(members[name]) for name, _, _ in site_outs}
        dump["final"] = np.stack(finals)
        np.savez(dump_path, **dump)
        del ref_sess, dump, members, finals
        gc.collect()
        print(f"[fp32 dump] -> {dump_path} ({os.path.getsize(dump_path) / 1e6:.0f}MB)", flush=True)
    else:
        print(f"[fp32 dump] reusing {dump_path}")

    dump = np.load(dump_path)  # lazy per-member
    ref_final = dump["final"]  # [feeds, T, D]
    quant_sites = list(quant.values())
    # the on-disk dump is keyed by NODE name (historical); map to site names here
    ref_abs = {site: dump[f"site::{node}"] for node, site in quant.items()}

    results = {}
    for mode in ("v9", "wo", "ao"):
        var_sess, site_outs_m, final_name_m = phase_session(mode)
        assert [s for _, s, _ in site_outs_m] == quant_sites
        var_inputs = {i.name for i in var_sess.get_inputs()}
        with np.load(os.path.join(feeds_dir, feeds[0])) as z0:
            missing = var_inputs - set(z0.files)
        assert not missing, f"{mode}: session wants inputs not in feeds: {missing}"
        out_names = [o for _, _, o in site_outs_m]
        sums = {s: None for s in quant_sites}
        counts = {s: 0 for s in quant_sites}
        fin_sum = None
        fin_count = 0
        for fi, fname in enumerate(feeds):
            with np.load(os.path.join(feeds_dir, fname)) as z:
                feed = {k: z[k] for k in z.files if k in var_inputs}
            ob_all = var_sess.run(out_names + [final_name_m], feed)
            ob, ob_final = ob_all[:-1], ob_all[-1]
            for (_node, s, _), b in zip(site_outs_m, ob):
                a = ref_abs[s][fi]  # [M, N] fp32 dump slice
                b2 = b.astype(np.float32).reshape(-1, a.shape[-1])
                d = np.abs(a - b2).sum(axis=0)
                sums[s] = d if sums[s] is None else sums[s] + d
                counts[s] += a.shape[0]
            dfin = np.abs(ob_final.astype(np.float64) - ref_final[fi].astype(np.float64))
            fin_sum = dfin if fin_sum is None else fin_sum + dfin
            fin_count += 1
            if fi % 20 == 0:
                print(f"  [{mode}] feed {fi + 1}/{len(feeds)}", flush=True)
        fin_profile = (fin_sum / fin_count).astype(np.float32)
        results[mode] = {
            "per_channel_mean": {s: (sums[s] / counts[s]).astype(np.float32) for s in quant_sites},
            "final_mean": float(fin_profile.mean()),
            "final_profile": fin_profile,
        }
        del var_sess
        gc.collect()
        print(f"[{mode}] done: final-output mean|delta|={results[mode]['final_mean']:.5f}", flush=True)
        # incremental save: a later-pass crash must not lose completed modes
        np.savez(
            os.path.join(out_dir, "delta_per_channel.npz"),
            **{f"{m}::{n}": results[m]["per_channel_mean"][n]
               for m in results for n in results[m]["per_channel_mean"]},
        )

    site_names = quant_sites
    chan = {name: int(ref_abs[name].shape[-1]) for name in site_names}
    np.savez(
        os.path.join(out_dir, "delta_per_channel.npz"),
        **{f"{mode}::{name}": results[mode]["per_channel_mean"][name]
           for mode in results for name in site_names},
    )
    np.savez(
        os.path.join(out_dir, "delta_final_output.npz"),
        **{f"{mode}::profile": results[mode]["final_profile"] for mode in results},
    )

    summary = {
        "feeds": len(feeds),
        "steps": stats["denoising_steps"],
        "seeds": stats["seeds"],
        "sites": len(site_names),
        "channel_counts": {name: int(chan[name]) for name in site_names},
        "final_output_mean_abs_delta": {m: float(results[m]["final_mean"]) for m in results},
        "per_site_split": {
            name: {
                "channels": int(chan[name]),
                "v9": float(results["v9"]["per_channel_mean"][name].mean()),
                "wo": float(results["wo"]["per_channel_mean"][name].mean()),
                "ao": float(results["ao"]["per_channel_mean"][name].mean()),
            }
            for name in site_names
        },
        "wo_over_v9_ratio_mean": float(np.mean([
            results["wo"]["per_channel_mean"][name].mean() / max(results["v9"]["per_channel_mean"][name].mean(), 1e-9)
            for name in site_names
        ])),
        "ao_over_v9_ratio_mean": float(np.mean([
            results["ao"]["per_channel_mean"][name].mean() / max(results["v9"]["per_channel_mean"][name].mean(), 1e-9)
            for name in site_names
        ])),
    }
    with open(os.path.join(out_dir, "delta_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print("\n── per-site error split (mean|delta| per channel, sorted by v9) ──")
    rank = sorted(site_names, key=lambda s: -summary["per_site_split"][s]["v9"])
    for s in rank[:15]:
        d = summary["per_site_split"][s]
        print(f"  {s:60s} v9={d['v9']:.4f} wo={d['wo']:.4f} ao={d['ao']:.4f} (N={d['channels']})")
    print(f"\nfinal-output mean|delta|: "
          f"v9={summary['final_output_mean_abs_delta']['v9']:.5f} "
          f"wo={summary['final_output_mean_abs_delta']['wo']:.5f} "
          f"ao={summary['final_output_mean_abs_delta']['ao']:.5f}")
    print(f"wo/v9={summary['wo_over_v9_ratio_mean']:.3f}  ao/v9={summary['ao_over_v9_ratio_mean']:.3f}")
    print(f"-> {out_dir}")


# ────────────────────────────── Part B: sensitivity ──────────────────────────────


def fold_v9_in_torch(model, evidence_dir, report):
    """Replicate the exact V9 fold (alpha=0.8, clamp=64, all 79 sites) in torch."""
    from export_denoiser_ort_calibrated import compute_fold_scale, fold_linear_module, fold_sa_block

    alpha = report.get("alpha", 0.8) or 0.8
    clamp = 64.0
    absmax = dict(np.load(os.path.join(evidence_dir, "calib_channel_absmax.npz")))
    n = 0
    for name, mod in model.denoiser.named_modules():
        if isinstance(mod, nn.Linear) and name in absmax:
            s = compute_fold_scale(absmax[name], mod.weight.detach().cpu().numpy(), alpha, clamp)
            fold_linear_module(mod, torch.from_numpy(s))
            n += 1
        elif mod.__class__.__name__ == "SDPATransformerEncoderLayer":
            key = f"{name}.qkv"
            if key in absmax:
                w = mod.self_attn.in_proj_weight.detach().cpu().numpy()
                s = compute_fold_scale(absmax[key], w, alpha, clamp)
                fold_sa_block(mod, torch.from_numpy(s), fp32_attention=True)
                n += 1
    print(f"folded {n} sites in torch (alpha={alpha}, clamp={clamp})")
    return n


def instrument_sites(model, report):
    """Capture outputs of the quantized sites: Linear forward hooks + qkv stash.

    The qkv wrapper replicates fold_sa_block's folded math EXACTLY (same post-fold
    weights, same 1.0000001 divisions) and stashes the qkv Gemm output.
    """
    quant_sites = set(quantized_nodes(report).values())
    linear_pat = re.compile(r"linear1|linear2")
    stash = {}
    handles = []

    def linear_hook(name):
        def hook(module, inputs, output):
            stash[name] = output
        return hook

    for name, mod in model.denoiser.named_modules():
        if isinstance(mod, nn.Linear) and linear_pat.search(name) and name in quant_sites:
            handles.append(mod.register_forward_hook(linear_hook(name)))

    n_qkv = 0
    for mod_name, mod in model.denoiser.named_modules():
        if mod.__class__.__name__ != "SDPATransformerEncoderLayer":
            continue
        site = f"{mod_name}.qkv"
        if site not in quant_sites:
            continue
        layer = mod
        nhead, head_dim = layer.nhead, layer.head_dim
        div_c = 1.0000001
        n_qkv += 1

        def instrumented_sa(x, attn_mask, _layer=layer, _nhead=nhead, _hd=head_dim, _div=div_c, _site=site):
            bs, seq_len, _ = x.shape
            x2d = x.reshape(-1, x.shape[-1])
            if getattr(_layer, "_sq_s", None) is not None:
                x2d = x2d / _layer._sq_s
            qkv = nn.functional.linear(x2d, _layer.self_attn.in_proj_weight, _layer.self_attn.in_proj_bias)
            qkv = qkv.reshape(bs, seq_len, -1)
            stash[_site] = qkv
            q, k, v = qkv.chunk(3, dim=-1)
            q = q.view(bs, seq_len, _nhead, _hd).transpose(1, 2)
            k = k.view(bs, seq_len, _nhead, _hd).transpose(1, 2)
            v = v.view(bs, seq_len, _nhead, _hd).transpose(1, 2)
            q = q / _div
            k = k / _div
            attn = nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=0.0)
            attn = attn / _div
            v = v / _div
            attn = attn.transpose(1, 2).reshape(bs, seq_len, -1)
            attn = _layer.self_attn.out_proj(attn)
            return _layer.dropout1(attn)

        layer._sa_block = instrumented_sa

    print(f"instrumented: linear hooks + {n_qkv} qkv stashers (target {len(quant_sites)} sites)")
    return stash, quant_sites


def contact_margin_loss(motion_rep, motion, lengths):
    """Proximity of every foot to its contact thresholds (the flip-prone frames).

    Mirrors ArdyMotionRep.inverse up to FK but keeps continuous speed/height.
    S = sum 1/(|m| + eps): frames at the decision boundary dominate the gradient.
    """
    import einops

    from ardy.geometry import cont6d_to_matrix
    from ardy.motion_rep.tools import compute_vel_xyz
    from ardy.skeleton.kinematics import fk
    from ardy.skeleton.transforms import global_rots_to_local_rots

    feats = motion_rep.unnormalize(motion)
    (root_positions, _heading, _local_joints, global_rot_data, _vel, _fc) = einops.unpack(
        feats, motion_rep.ps, "batch time *"
    )
    global_rot_mats = cont6d_to_matrix(global_rot_data)
    local_rot_mats = global_rots_to_local_rots(global_rot_mats, motion_rep.skeleton)
    _, global_positions, _ = fk(local_rot_mats, root_positions, motion_rep.skeleton)
    velocities = compute_vel_xyz(global_positions, motion_rep.fps, lengths=lengths)
    fid = list(motion_rep.skeleton.left_foot_joint_idx) + list(motion_rep.skeleton.right_foot_joint_idx)
    speed = velocities[:, :, fid, :].norm(dim=-1)  # [B,T,4]
    height = global_positions[:, :, fid, 1]
    m_v = (VEL_THRES - speed) / VEL_THRES
    m_h = (HEIGHT_THRES - height) / HEIGHT_THRES
    prox = 1.0 / (m_v.abs() + MARGIN_EPS) + 1.0 / (m_h.abs() + MARGIN_EPS)
    return prox.sum(), (m_v, m_h, speed, height)


def cmd_sensitivity(args):
    torch.set_num_threads(8)
    assert_headroom(2.2)  # torch model ~1.5 GiB peak footprint
    evidence_dir = args.evidence_dir or default_evidence(args.model)
    report = load_quant_report(evidence_dir)
    stats = load_calib_stats(evidence_dir)

    from ardy.model.load_model import load_model
    from ardy.model.loading import get_env_var
    from ardy.model.registry import resolve_model_name

    checkpoints_dir = args.checkpoints_dir or get_env_var("CHECKPOINTS_DIR")
    resolved = resolve_model_name(args.model, checkpoints_dir=checkpoints_dir)
    print(f"loading {resolved} ...", flush=True)
    model = load_model(resolved, device="cpu", checkpoints_dir=checkpoints_dir, text_encoder=False)
    model.eval()

    from export_denoiser_ort_calibrated import WRAPPER_ARG_ORDER, load_feed_tensors

    fold_v9_in_torch(model, evidence_dir, report)
    stash, quant_sites = instrument_sites(model, report)

    feeds_dir = os.path.join(evidence_dir, "calib_feeds")
    seeds = sorted({int(p.split("_")[0][1:]) for p in os.listdir(feeds_dir) if p.endswith(".npz")})
    num_steps = int(stats["denoising_steps"])
    all_steps = sorted(int(p.split("step")[1].split(".")[0]) for p in os.listdir(feeds_dir)
                       if p.startswith(f"s{seeds[0]}_"))
    use_steps = all_steps[-args.last_steps:]
    print(f"seeds={seeds} steps={num_steps} using last steps={use_steps}")

    fps = model.motion_rep.fps
    num_frames = int(stats["num_frames"])
    n_gen_tok = model.gen_horizon_len // model.num_frames_per_token
    use_timesteps, _map = model.diffusion.space_timesteps(num_steps)
    model.diffusion.calc_diffusion_vars(use_timesteps)
    lengths = torch.tensor([num_frames])
    motion_len_pad = int(np.ceil(num_frames / model.num_frames_per_token)) * model.num_frames_per_token
    # ensure_batched-decorated helpers require tensor args (ndim access) — keep int32 tensor
    motion_len_pad_t = torch.tensor([motion_len_pad], dtype=torch.int32)
    motion_pad_mask = torch.arange(motion_len_pad)[None, :] < motion_len_pad

    grad_sums = {s: None for s in quant_sites}
    grad_sq = {s: None for s in quant_sites}
    n_back = 0
    margins_log = []
    for seed in seeds:
        for step in use_steps:
            tensors = load_feed_tensors(os.path.join(feeds_dir, f"s{seed}_step{step:02d}.npz"))
            args_in = tuple(tensors.get(n) for n in WRAPPER_ARG_ORDER)
            x = tensors["x"]
            gen_mask = tensors["generation_token_mask"].bool()
            t_raw = num_steps - 1 - step
            stash.clear()
            pred = model.denoiser(*args_in)
            captured = {k: v for k, v in stash.items() if k in quant_sites}
            assert len(captured) == len(quant_sites), f"captured {len(captured)}/{len(quant_sites)} sites"
            gen_t = x[gen_mask].reshape(1, n_gen_tok, x.shape[-1])
            gen_clean = pred[gen_mask].reshape(1, n_gen_tok, x.shape[-1])
            # NOTE: no torch.no_grad here — x_tm1 must carry the graph from `pred`
            # (captured site outputs) into the decode, or prox has no grad_fn.
            x_tm1 = model.sampler(gen_t, gen_clean, torch.tensor([t_raw]))
            x_final = x.clone()
            x_final[gen_mask] = x_tm1.reshape(-1, x.shape[-1])
            motion = model.hybrid.get_explicit_motion_from_hybrid(
                x_final, motion_pad_mask, motion_len_pad_t, motion_mask=None
            )
            prox, (m_v, m_h, speed, height) = contact_margin_loss(model.motion_rep, motion, lengths)
            margins_log.append({
                "seed": seed, "step": step,
                "S": float(prox.detach()),
                "min_abs_margin_v": float(m_v.detach().abs().min()),
                "min_abs_margin_h": float(m_h.detach().abs().min()),
                "near_boundary_v_lt_0.1": int((m_v.detach().abs() < 0.10).sum()),
                "near_boundary_h_lt_0.1": int((m_h.detach().abs() < 0.10).sum()),
                "contacts_ref": ((m_v.detach() > 0) & (m_h.detach() > 0)).cpu().numpy().astype(bool).tolist(),
            })
            outs = list(captured.values())
            grads = torch.autograd.grad(prox, outs, allow_unused=True)
            for (site, _), g in zip(captured.items(), grads):
                if g is None:
                    continue
                g2 = g.detach().reshape(-1, g.shape[-1])
                s1 = g2.abs().sum(dim=0)
                s2 = (g2 ** 2).sum(dim=0)
                grad_sums[site] = s1 if grad_sums[site] is None else grad_sums[site] + s1
                grad_sq[site] = s2 if grad_sq[site] is None else grad_sq[site] + s2
            n_back += 1
            print(f"seed {seed} step {step}: S={float(prox.detach()):.2f} "
                  f"min|m_v|={margins_log[-1]['min_abs_margin_v']:.4f} "
                  f"near_v={margins_log[-1]['near_boundary_v_lt_0.1']}", flush=True)

    sens_mean = {s: (grad_sums[s] / n_back).numpy().astype(np.float32) for s in quant_sites}
    sens_rms = {s: (grad_sq[s] / n_back).sqrt().numpy().astype(np.float32) for s in quant_sites}
    out_dir = os.path.expanduser(args.out_dir)
    os.makedirs(out_dir, exist_ok=True)
    np.savez(os.path.join(out_dir, "contact_sensitivity.npz"),
             **{f"mean::{s}": sens_mean[s] for s in quant_sites},
             **{f"rms::{s}": sens_rms[s] for s in quant_sites})
    meta = {"n_backprops": n_back, "steps": use_steps, "seeds": seeds,
            "loss": "S = sum_{frames,feet} 1/(|m_v|/norm+0.05) + 1/(|m_h|/norm+0.05)",
            "thresholds": {"vel": VEL_THRES, "height": HEIGHT_THRES},
            "margins": [{k: (v.tolist() if isinstance(v, (np.ndarray, torch.Tensor)) else v)
                         for k, v in row.items()} for row in margins_log]}
    with open(os.path.join(out_dir, "sensitivity_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    print("\n── top sites by total gradient mass ──")
    tot = sorted(quant_sites, key=lambda s: -float(sens_mean[s].sum()))
    for s in tot[:10]:
        print(f"  {s:60s} sum={float(sens_mean[s].sum()):.3e}")
    print(f"-> {out_dir}")


# ────────────────────────────── Part C: select ──────────────────────────────


def cmd_select(args):
    out_dir = os.path.expanduser(args.out_dir)
    delta = np.load(os.path.join(out_dir, "delta_per_channel.npz"))
    sens = np.load(os.path.join(out_dir, "contact_sensitivity.npz"))
    sites = sorted({k.split("::", 1)[1] for k in delta.files})
    gkey = "rms" if args.grad_mode == "rms" else "mean"
    risk = {}
    report_rows = []
    for s in sites:
        d = delta[f"v9::{s}"].astype(np.float64)
        g = sens[f"{gkey}::{s}"].astype(np.float64)
        assert d.shape == g.shape, f"{s}: delta {d.shape} vs grad {g.shape}"
        r = d * g
        risk[s] = r
        order = np.argsort(-r)
        total = float(r.sum())
        k50 = next((i + 1 for i in range(len(order)) if r[order[:i + 1]].sum() >= 0.5 * total), len(order))
        k70 = next((i + 1 for i in range(len(order)) if r[order[:i + 1]].sum() >= 0.7 * total), len(order))
        report_rows.append({
            "site": s, "channels": int(d.shape[0]), "risk_total": total,
            "risk_top1_frac": float(r[order[0]] / max(total, 1e-30)),
            "k_for_50pct": int(k50), "k_for_70pct": int(k70),
            "top8_channels": [int(i) for i in order[:8]],
        })
    report_rows.sort(key=lambda row: -row["risk_total"])
    selection, k_used = {}, {}
    for row in report_rows:
        s = row["site"]
        r = risk[s]
        order = np.argsort(-r)
        if args.coverage < 1.0:
            k = row[f"k_for_{int(args.coverage * 100)}pct"]
        else:
            k = args.k_fixed
        k = max(2, min(k, args.k_cap, r.shape[0]))
        selection[s] = sorted(int(i) for i in order[:k])
        k_used[s] = k
    payload = {
        "policy": {
            "risk": f"mean|delta_v9| * {gkey}|grad|",
            "coverage": args.coverage, "k_cap": args.k_cap, "k_fixed": args.k_fixed,
        },
        "k_per_site": k_used,
        "channels": selection,
        "site_report": report_rows,
        "total_channels_fp32": int(sum(k_used.values())),
        "total_channels_int8": int(sum(int(r.shape[0]) for r in risk.values())),
    }
    with open(os.path.join(out_dir, "selection.json"), "w") as f:
        json.dump(payload, f, indent=2)
    np.savez(os.path.join(out_dir, "risk_per_channel.npz"),
             **{f"risk::{s}": risk[s].astype(np.float32) for s in sites})

    print(f"selection: {payload['total_channels_fp32']} fp32-exact channels of "
          f"{payload['total_channels_int8']} int8 channels")
    print("\n── top 12 sites by contact risk ──")
    for row in report_rows[:12]:
        print(f"  {row['site']:60s} risk={row['risk_total']:.3e} top1frac={row['risk_top1_frac']:.2f} "
              f"k50={row['k_for_50pct']} k70={row['k_for_70pct']}")
    print(f"-> {out_dir}/selection.json")


# ────────────────────────────── CLI ──────────────────────────────


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)

    pd = sub.add_parser("delta", help="per-channel quantization perturbation + wo/ao decomposition")
    pd.add_argument("--model", required=True)
    pd.add_argument("--evidence-dir", default=None)
    pd.add_argument("--out-dir", default=None)

    ps = sub.add_parser("sensitivity", help="torch autograd contact-margin sensitivity")
    ps.add_argument("--model", required=True)
    ps.add_argument("--checkpoints-dir", default=None)
    ps.add_argument("--evidence-dir", default=None)
    ps.add_argument("--out-dir", default=None)
    ps.add_argument("--duration", type=float, default=2.0)
    ps.add_argument("--last-steps", type=int, default=3, help="use the N last denoising steps per seed")

    pc = sub.add_parser("select", help="combine delta*sensitivity -> selection.json")
    pc.add_argument("--model", required=True)
    pc.add_argument("--evidence-dir", default=None)
    pc.add_argument("--out-dir", default=None)
    pc.add_argument("--coverage", type=float, default=0.7, help="per-site risk mass to cover")
    pc.add_argument("--k-cap", type=int, default=32)
    pc.add_argument("--k-fixed", type=int, default=16)
    pc.add_argument("--grad-mode", choices=("mean", "rms"), default="mean")
    return p.parse_args()


def main():
    args = parse_args()
    if args.out_dir is None:
        args.out_dir = os.path.join(default_evidence(args.model), "contact_aware")
    if args.cmd == "delta":
        cmd_delta(args)
    elif args.cmd == "sensitivity":
        cmd_sensitivity(args)
    else:
        cmd_select(args)


if __name__ == "__main__":
    main()
