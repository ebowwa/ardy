#!/usr/bin/env python
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CONTACT-CHANNEL-AWARE int8: per-output-channel fp32-exact rows inside V9's QDQ graph.

Failure being fixed: V9 (SmoothQuant-lite alpha=0.8, int8 on qkv|linear1|linear2) fails
foot_contact_agreement on seeds 7 (0.9375) and 99 (0.7875). fc = (foot speed < 0.10 m/s)
AND (foot height < 0.15 m) from FK'd positions — hard thresholds, so distributed latent
perturbations flip boundary frames. attrib_contact_sensitivity.py ranks every (site,
output channel) by flip risk = mean|delta_v9| * contact-gradient. This script takes the
top-risk channels per site and makes them EXACTLY fp32 while keeping everything else
int8:

  for each selected row r of a quantized Gemm y = x @ W^T + b:
      W_int8[r] <- 0, b[r] <- 0                       (main int8 Gemm contributes nothing)
      y[r]  =  Gemm_fp32(x, W_fp32[r], b_fp32[r])     (exact residual Gemm, k rows)
      y    +=  Proj(y_res)                            (constant one-hot [k, N] projector)

Non-selected rows are untouched (bitwise-identical int8 path), selected rows are exact
fp32 (up to float associativity). Extra FLOPs ~ k*(K+N)/(K*N) per site (~6% at k=16,
N=K=512). The QDQ pattern around the main Gemm is unchanged, so ORT's QGemm fusion
still applies.

Subcommands:
  build    apply the selection -> new ONNX (denoiser_int8static_u8a8_v10_ca.onnx)
  verify   exactness proof (numpy-level, per selected row) + final-output improvement
           + latency probe over the 80 spy feeds (untimed diagnostic; the strict gate
           stays the authority)
"""

import argparse
import gc
import json
import os
import sys
import time

import numpy as np

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, os.path.join(REPO_ROOT, "scripts"))
sys.path.insert(0, os.path.join(REPO_ROOT, "scripts", "experiments"))


def default_evidence(model):
    return os.path.expanduser(f"~/ort_trial_calib/{model}")


def mem_available_gib() -> float:
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 1024 / 1024
    return 0.0


def assert_headroom(min_gib: float) -> None:
    avail = mem_available_gib()
    print(f"MemAvailable: {avail:.1f} GiB (required >= {min_gib:.1f})", flush=True)
    if avail < min_gib:
        raise SystemExit(f"board RAM headroom {avail:.1f} GiB < {min_gib:.1f} GiB — wait (serial protocol).")


# ────────────────────────────── graph helpers ──────────────────────────────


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


def _replace_initializer(model, name, array):
    from onnx import numpy_helper

    for i in model.graph.initializer:
        if i.name == name:
            i.CopyFrom(numpy_helper.from_array(array, name))
            return
    model.graph.initializer.append(numpy_helper.from_array(array, name))


def _add_graph_outputs(model, names):
    from onnx import TensorProto, helper

    existing = {o.name for o in model.graph.output}
    for name in names:
        if name in existing:
            continue
        model.graph.output.append(helper.make_tensor_value_info(name, TensorProto.FLOAT, None))


WALKABLE = {"Reshape", "Transpose", "Squeeze", "Unsqueeze", "Flatten", "Identity",
            "DequantizeLinear"}


def _const_value(model, name):
    """numpy value of an initializer or Constant-node output, else None."""
    from onnx import numpy_helper

    for i in model.graph.initializer:
        if i.name == name:
            return numpy_helper.to_array(i)
    for n in model.graph.node:
        if n.op_type == "Constant" and n.output and n.output[0] == name:
            for a in n.attribute:
                if a.name == "value":
                    return numpy_helper.to_array(a.t)
    return None


def site_orig_fp32_input(v9_model, node):
    """(t0, factor): exact fp32 input tensor of a quantized site + scale to apply.

    ORT may place the QDQ pair above value-preserving ops and constant Div/Mul
    (the SmoothQuant fold division). Walk up to the QuantizeLinear; fold any
    constant Div/Mul into the returned factor so the residual Gemm can consume
    the pre-Q tensor while computing the same values the main Gemm sees.
    """
    """Original (pre-quantization) fp32 input tensor of a quantized site node.

    ORT may place the QDQ pair above value-preserving ops (Reshape/Div chains).
    Walk up through those ops (and the DQ) to the QuantizeLinear; its input is the
    exact fp32 tensor the activation quantization consumed — the right feed for the
    exact fp32 residual Gemm.
    """
    by_out = _find_nodes_by_output(v9_model)  # fresh: node indices shift during surgery
    t = node.input[0]
    q = None
    factor = None  # scalar or [K] vector; values the Gemm sees == t * factor
    trace = []
    for _ in range(8):
        if t not in by_out:
            trace.append(f"{t}=<NO PRODUCER>")
            break
        producer = v9_model.graph.node[by_out[t]]
        trace.append(f"{t}<-{producer.op_type}")
        if producer.op_type == "QuantizeLinear":
            q = producer
            break
        if producer.op_type in ("Div", "Mul") and len(producer.input) == 2:
            c = _const_value(v9_model, producer.input[1])
            if c is not None:
                factor = c.astype(np.float64) if factor is None else (
                    factor / c if producer.op_type == "Div" else factor * c)
                t = producer.input[0]
                continue
            break
        if producer.op_type in WALKABLE and producer.input:
            t = producer.input[0]
            continue
        break
    assert q is not None, f"no QuantizeLinear upstream of {node.name} trace={trace}"
    return q.input[0], factor


def site_quant_params(v9_model, node):
    """(int8 q [N,K], row scale [N], int8 weight initializer name)."""
    from onnx import numpy_helper

    by_out = _find_nodes_by_output(v9_model)  # fresh: node indices shift during surgery
    w_dq_name = node.input[1]
    dq = v9_model.graph.node[by_out[w_dq_name]]
    assert dq.op_type == "DequantizeLinear", f"site weight {w_dq_name} not DQ output"
    q = numpy_helper.to_array(next(i for i in v9_model.graph.initializer if i.name == dq.input[0]))
    scale = numpy_helper.to_array(next(i for i in v9_model.graph.initializer if i.name == dq.input[1]))
    zp = (numpy_helper.to_array(next(i for i in v9_model.graph.initializer if i.name == dq.input[2]))
          if len(dq.input) > 2 else np.zeros(1))
    axis = 1
    for a in dq.attribute:
        if a.name == "axis":
            axis = a.i
    assert axis == 0, f"expected per-row (axis 0) weight quant, got axis {axis}"
    assert np.all(zp == 0), "expected symmetric int8 weights (zp=0)"
    return q.astype(np.int8), scale.astype(np.float32), dq.input[0]


# ────────────────────────────── build ──────────────────────────────


def cmd_build(args):
    import onnx
    from onnx import helper, numpy_helper

    evidence_dir = args.evidence_dir or default_evidence(args.model)
    sel_path = os.path.expanduser(args.selection)
    with open(sel_path) as f:
        selection = json.load(f)
    channels_by_site = selection["channels"]
    print(f"selection policy: {selection['policy']}")
    print(f"sites: {len(channels_by_site)}, fp32-exact channels total: {selection['total_channels_fp32']}")

    # selection keys are SITE names; translate to graph NODE names via the quant report
    with open(os.path.join(evidence_dir, "quant_scales.json")) as f:
        node_to_site = json.load(f)["node_to_site_map"]
    site_to_node = {site: node for node, site in node_to_site.items()}
    channels = {}
    for site, rows in channels_by_site.items():
        node = site_to_node.get(site)
        assert node is not None, f"site {site} not in quant report"
        channels[node] = rows

    v9 = onnx.load(os.path.join(evidence_dir, args.int8_name))
    fp32 = onnx.load(os.path.join(evidence_dir, args.fp32_name))

    by_name = {n.name: n for n in v9.graph.node}
    fp32_by_name = {n.name: n for n in fp32.graph.node}

    expose = []
    n_sites_patched, rows_total = 0, 0
    factors_meta = {}
    init_counter = [0]

    def add_init(array):
        name = f"ca_init_{init_counter[0]}"
        init_counter[0] += 1
        v9.graph.initializer.append(numpy_helper.from_array(array, name))
        return name

    for node_name, rows in channels.items():
        node = by_name.get(node_name)
        assert node is not None, f"node {node_name} not in V9 graph"
        assert node.op_type == "Gemm", f"V10 surgery supports Gemm sites; {node_name} is {node.op_type}"
        fnode = fp32_by_name.get(node_name)
        assert fnode is not None and fnode.op_type == "Gemm", f"fp32 counterpart missing for {node_name}"

        q_int8, _scale, q_init_name = site_quant_params(v9, node)
        w_fp32 = _init_array(fp32, fnode.input[1]).astype(np.float32)
        assert q_int8.shape == w_fp32.shape, \
            f"{node_name}: weight shape mismatch {q_int8.shape} vs {w_fp32.shape}"
        N = q_int8.shape[0]
        rows = sorted(int(r) for r in rows)
        assert all(0 <= r < N for r in rows), f"{node_name}: rows out of range"

        has_bias = len(node.input) > 2 and node.input[2]
        b_fp32 = (_init_array(fp32, fnode.input[2]).astype(np.float32)
                  if has_bias else np.zeros(N, np.float32))

        # main int8 path: selected rows contribute exactly nothing
        q_zeroed = q_int8.copy()
        q_zeroed[rows, :] = 0
        _replace_initializer(v9, q_init_name, q_zeroed)
        if has_bias:
            # ORT QDQ moves Gemm biases to int32:  bias -> Q(int32) -> DQ -> Gemm.
            # Zero the QUANTIZED bias rows so the DQ output is exactly 0 there.
            dq_b = v9.graph.node[_find_nodes_by_output(v9)[node.input[2]]]
            if dq_b.op_type == "DequantizeLinear":
                b_q = _init_array(v9, dq_b.input[0])
                b_zp = (_init_array(v9, dq_b.input[2]).astype(np.float64)
                        if len(dq_b.input) > 2 else np.zeros(1))
                assert np.all(b_zp == 0), "expected symmetric int32 bias (zp=0)"
                b_q = b_q.copy()
                b_q[rows] = 0
                _replace_initializer(v9, dq_b.input[0], b_q)
            else:
                b_plain = _init_array(v9, node.input[2]).astype(np.float32)
                b_plain[rows] = 0.0
                _replace_initializer(v9, node.input[2], b_plain)

        # exact fp32 residual path
        t0, factor = site_orig_fp32_input(v9, node)
        w2 = np.ascontiguousarray(w_fp32[rows, :])
        b2 = np.ascontiguousarray(b_fp32[rows])
        if factor is not None:
            # the pre-Q tensor is off by a constant Div/Mul (SmoothQuant fold):
            # (x*f) @ W^T + b == x @ (W*f)^T + b
            w2 = np.ascontiguousarray(w2 * factor[None, :].astype(np.float32))
        factors_meta[node_name] = None if factor is None else np.asarray(factor).ravel().tolist()
        k = len(rows)
        P = np.zeros((k, N), np.float32)
        P[np.arange(k), rows] = 1.0

        main_out = node.output[0]
        ca_main = f"{node_name}/ca_main"
        node.output[0] = ca_main
        res_out = f"{node_name}/ca_res"
        proj_out = f"{node_name}/ca_proj"
        pos = list(n.name for n in v9.graph.node).index(node_name)
        shape_name = add_init(np.array([-1, w_fp32.shape[1]], dtype=np.int64))
        t0_2d = f"{node_name}/ca_t0_2d"
        v9.graph.node.insert(pos + 1, helper.make_node(
            "Reshape", [t0, shape_name], [t0_2d], name=f"{node_name}/ca_t0_reshape"))
        v9.graph.node.insert(pos + 2, helper.make_node(
            "Gemm", [t0_2d, add_init(w2), add_init(b2)], [res_out], transB=1,
            name=f"{node_name}/ca_res_gemm"))
        v9.graph.node.insert(pos + 3, helper.make_node(
            "MatMul", [res_out, add_init(P)], [proj_out], name=f"{node_name}/ca_proj"))
        v9.graph.node.insert(pos + 4, helper.make_node(
            "Add", [ca_main, proj_out], [main_out], name=f"{node_name}/ca_add"))
        expose.extend([t0, ca_main, main_out])
        n_sites_patched += 1
        rows_total += k

    _add_graph_outputs(v9, expose)
    out_path = os.path.join(evidence_dir, args.suffix)
    # NOTE: no onnx.checker here — it demands concrete shapes on graph outputs,
    # ORT (which accepts unknown dims, proven by the delta instrumentation) is the judge.
    onnx.save(v9, out_path)
    print(f"patched {n_sites_patched} sites, {rows_total} fp32-exact rows total")
    print(f"saved -> {out_path}  size={os.path.getsize(out_path) / 1e6:.0f}MB")

    meta = {
        "selection": sel_path,
        "policy": selection["policy"],
        "suffix": args.suffix,
        "sites_patched": n_sites_patched,
        "rows_fp32": rows_total,
        "per_site_rows": {n: len(r) for n, r in channels.items()},
        "t0_factors": factors_meta,
        "structure": "W_int8[r]=0, b[r]=0; y[r] = Gemm_fp32(x, W[r], b[r]) projected via one-hot Add",
    }
    with open(os.path.join(evidence_dir, args.suffix.replace(".onnx", "_meta.json")), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"meta -> {evidence_dir}/{args.suffix.replace('.onnx', '_meta.json')}")


# ────────────────────────────── verify ──────────────────────────────


def _sess(path_or_bytes, opt_all=True, threads=8):
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    so.graph_optimization_level = (
        ort.GraphOptimizationLevel.ORT_ENABLE_ALL if opt_all
        else ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    )
    return ort.InferenceSession(path_or_bytes, so, providers=["CPUExecutionProvider"])


def cmd_verify(args):
    import onnx
    from onnx import numpy_helper

    assert_headroom(2.5)
    evidence_dir = args.evidence_dir or default_evidence(args.model)
    with open(os.path.join(evidence_dir, args.suffix.replace(".onnx", "_meta.json"))) as f:
        meta = json.load(f)
    t0_factors = meta.get("t0_factors", {})
    if "selection" in meta:
        channels_by_site = {n: sorted(int(r) for r in rows)
                            for n, rows in json.load(open(meta["selection"]))["channels"].items()}
        with open(os.path.join(evidence_dir, "quant_scales.json")) as f:
            node_to_site = json.load(f)["node_to_site_map"]
        site_to_node = {site: node for node, site in node_to_site.items()}
        channels = {site_to_node[site]: rows for site, rows in channels_by_site.items()}
    else:
        channels_by_site, channels = {}, {}  # DC-only graph: no row surgery to check
    v10_path = os.path.join(evidence_dir, args.suffix)

    # per-site numpy-level exactness: y[r] must equal x @ W[r]^T + b[r] exactly-ish,
    # and ca_main[r] must be exactly 0 (zeroed int8 rows + zeroed bias rows)
    proto = onnx.load(v10_path)
    by_name = {n.name: n for n in proto.graph.node}
    inits = {i.name: numpy_helper.to_array(i) for i in proto.graph.initializer}
    by_out = _find_nodes_by_output(proto)
    fp32 = onnx.load(os.path.join(evidence_dir, "denoiser_fp32_folded.onnx"))
    fp32_inits = {i.name: numpy_helper.to_array(i) for i in fp32.graph.initializer}
    fp32_by_name = {n.name: n for n in fp32.graph.node}
    del fp32

    def effective_weight_bias(node):
        """Dequantized (weight, bias) actually entering the Gemm, via DQ chains."""
        w, b = None, None
        dq_w = proto.graph.node[by_out[node.input[1]]]
        assert dq_w.op_type == "DequantizeLinear"
        wq = inits[dq_w.input[0]].astype(np.float32)
        ws = inits[dq_w.input[1]].astype(np.float32)
        w = wq * ws.reshape(-1, 1)  # per-row scale; zp == 0 (asserted at build)
        if len(node.input) > 2 and node.input[2]:
            dq_b = proto.graph.node[by_out[node.input[2]]]
            if dq_b.op_type == "DequantizeLinear":
                bq = inits[dq_b.input[0]].astype(np.float32)
                bs = inits[dq_b.input[1]].astype(np.float32)
                b = bq * bs
            else:
                b = inits[node.input[2]].astype(np.float32)
        return w, b

    t0_map, main_map = {}, {}
    w_eff, b_eff = {}, {}
    for node_name, node in by_name.items():
        if node.op_type != "Gemm" or node_name.endswith("/ca_res_gemm"):
            continue
        if node_name in channels:
            t0_map[node_name] = site_orig_fp32_input(proto, node)[0]  # (t0, factor) tuple
            # after surgery node.output[0] is ca_main (zeros at selected rows);
            # the true site output is produced by the inserted ca_add
            add_node = next(n for n in proto.graph.node if n.name == f"{node_name}/ca_add")
            main_map[node_name] = add_node.output[0]
            w, b = effective_weight_bias(node)
            w_eff[node_name], b_eff[node_name] = w, b
    del proto

    feeds_dir = os.path.join(evidence_dir, "calib_feeds")
    feeds = sorted(p for p in os.listdir(feeds_dir) if p.endswith(".npz"))
    sess_v10_b = _sess(v10_path, opt_all=False)
    input_names = {i.name for i in sess_v10_b.get_inputs()}
    check_sites = list(channels)
    fetch = []
    for s in check_sites:
        fetch += [t0_map[s], f"{s}/ca_main", main_map[s]]

    worst_main0 = 0.0
    worst_exact = 0.0
    per_site_ex = {}
    n_checked = 0
    with np.load(os.path.join(feeds_dir, feeds[0])) as z:
        feed0 = {k: z[k] for k in z.files if k in input_names}
    outs = sess_v10_b.run(fetch, feed0)
    for i, s in enumerate(check_sites):
        t0 = outs[3 * i + 0].reshape(-1, outs[3 * i + 0].shape[-1]).astype(np.float32)
        ca_main = outs[3 * i + 1].reshape(-1, outs[3 * i + 1].shape[-1])
        y = outs[3 * i + 2].reshape(-1, outs[3 * i + 2].shape[-1]).astype(np.float32)
        rows = np.array(channels[s])
        W = w_eff[s]
        b = b_eff[s] if b_eff[s] is not None else np.zeros(W.shape[0], np.float32)
        if ca_main.shape[0] == t0.shape[0] and t0.shape[0] > 0:
            m0 = float(np.abs(ca_main[:, rows]).max())
            worst_main0 = max(worst_main0, m0)
            fnode = fp32_by_name[s]
            W_exact = fp32_inits[fnode.input[1]].astype(np.float32)
            b_exact = (fp32_inits[fnode.input[2]].astype(np.float32)
                       if len(fnode.input) > 2 and fnode.input[2] else np.zeros(W_exact.shape[0], np.float32))
            fac = t0_factors.get(s)
            t0v = t0.astype(np.float64) * (np.asarray(fac, np.float64)[None, :] if fac else 1.0)
            exact = (t0v @ W_exact[rows, :].T.astype(np.float64) + b_exact[rows][None, :]).astype(np.float32)
            ex = float(np.abs(y[:, rows] - exact).max())
            per_site_ex[s] = ex
            worst_exact = max(worst_exact, ex)
            n_checked += 1
    del sess_v10_b
    gc.collect()
    print(f"exactness over {n_checked} sites (feed 0): max|ca_main[rows]|={worst_main0:.3e} (want 0), "
          f"max|y[rows] - (x@W+b)|={worst_exact:.3e} (want ~1e-5)")
    for s2, ex in sorted(per_site_ex.items(), key=lambda kv: -kv[1])[:5]:
        print(f"  worst site {s2}: {ex:.3e}")

    # final-output improvement + latency with fused sessions.
    # pass 1: fp32 references alone (store tiny per-feed final outputs), then pass 2
    # with baseline int8 + V10 — keeps peak RSS to ~1 session-equivalent per phase.
    fp32_path = os.path.join(evidence_dir, "denoiser_fp32_folded.onnx")
    v9_path = os.path.join(evidence_dir, args.baseline_name)
    sess_fp32 = _sess(fp32_path)
    names_fp32 = {i.name for i in sess_fp32.get_inputs()}
    refs = []
    for fi, fname in enumerate(feeds):
        with np.load(os.path.join(feeds_dir, fname)) as z:
            feed = {k: z[k] for k in z.files if k in names_fp32}
        refs.append(sess_fp32.run(None, feed)[0].astype(np.float64))
        if fi % 20 == 0:
            print(f"  [fp32 ref] feed {fi + 1}/{len(feeds)}", flush=True)
    del sess_fp32
    gc.collect()

    sess_v9 = _sess(v9_path)
    sess_v10 = _sess(v10_path)
    names10 = {i.name for i in sess_v10.get_inputs()}
    names9 = {i.name for i in sess_v9.get_inputs()}
    assert names10 == names9, "V10/V9 input sets differ"

    sums = {"v9": None, "v10": None}
    lat = {"v9": [], "v10": []}
    for fi, fname in enumerate(feeds):
        with np.load(os.path.join(feeds_dir, fname)) as z:
            feed = {k: z[k] for k in z.files if k in names10}
        t1 = time.time()
        o_v9 = sess_v9.run(None, feed)[0]
        t2 = time.time()
        o_v10 = sess_v10.run(None, feed)[0]
        t3 = time.time()
        lat["v9"].append(t2 - t1)
        lat["v10"].append(t3 - t2)
        o_ref = refs[fi]
        d9 = np.abs(o_v9.astype(np.float64) - o_ref)
        d10 = np.abs(o_v10.astype(np.float64) - o_ref)
        sums["v9"] = d9 if sums["v9"] is None else sums["v9"] + d9
        sums["v10"] = d10 if sums["v10"] is None else sums["v10"] + d10
        if fi % 20 == 0:
            print(f"  feed {fi + 1}/{len(feeds)}", flush=True)
    mean9 = float(sums["v9"].mean())
    mean10 = float(sums["v10"].mean())
    print(f"\nfinal-output mean|delta| vs fp32 (per-feed refs): v9={mean9:.5f} v10={mean10:.5f} "
          f"({(1 - mean10 / mean9) * 100:.1f}% lower)")
    for m in ("v9", "v10"):
        a = np.array(lat[m][1:])
        print(f"latency [{m}]: median={np.median(a) * 1000:.1f}ms mean={a.mean() * 1000:.1f}ms")
    del sess_fp32, sess_v9, sess_v10
    gc.collect()

    out_dir = os.path.join(evidence_dir, "contact_aware")
    os.makedirs(out_dir, exist_ok=True)
    report = {
        "suffix": args.suffix,
        "feeds": len(feeds),
        "exactness": {"max_abs_ca_main_selected_rows": worst_main0,
                      "max_abs_residual_vs_numpy": worst_exact, "sites_checked": n_checked},
        "final_mean_abs_delta": {"v9": mean9, "v10": mean10},
        "improvement_frac": float(1 - mean10 / mean9),
        "latency_ms_median": {m: float(np.median(np.array(v[1:])) * 1000) for m, v in lat.items()},
        "rows_fp32": meta["rows_fp32"],
    }
    rp = os.path.join(out_dir, f"verify_{args.suffix.replace('.onnx', '')}.json")
    with open(rp, "w") as f:
        json.dump(report, f, indent=2)
    print(f"-> {rp}")


# ────────────────────────────── CLI ──────────────────────────────


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)

    pb = sub.add_parser("build", help="apply selection.json -> V10 ONNX")
    pb.add_argument("--model", required=True)
    pb.add_argument("--evidence-dir", default=None)
    pb.add_argument("--selection", default=None)
    pb.add_argument("--int8-name", default="denoiser_int8static_u8a8_v9_a08.onnx",
                    help="baseline QDQ int8 graph the surgery is applied to")
    pb.add_argument("--fp32-name", default="denoiser_fp32_folded.onnx",
                    help="folded fp32 counterpart providing exact weights/biases")
    pb.add_argument("--suffix", default="denoiser_int8static_u8a8_v10_ca.onnx")

    pv = sub.add_parser("verify", help="exactness + improvement + latency probe")
    pv.add_argument("--model", required=True)
    pv.add_argument("--evidence-dir", default=None)
    pv.add_argument("--suffix", default="denoiser_int8static_u8a8_v10_ca.onnx")
    pv.add_argument("--baseline-name", default="denoiser_int8static_u8a8_v9_a08.onnx",
                    help="int8 baseline the improvement stats are measured against")

    pd = sub.add_parser("build-dc",
                        help="V11: DC bias correction - E[x]@e_w^T folded into Gemm biases")
    pd.add_argument("--model", required=True)
    pd.add_argument("--evidence-dir", default=None)
    pd.add_argument("--int8-name", default="denoiser_int8static_u8a8_v9_a08.onnx",
                    help="baseline QDQ int8 graph (V9, or the V10 output to stack on)")
    pd.add_argument("--fp32-name", default="denoiser_fp32_folded.onnx")
    pd.add_argument("--suffix", default="denoiser_int8static_u8a8_v11_dc.onnx")
    return p.parse_args()


def cmd_build_dc(args):
    """V11: fold the DC component of the weight-rounding error into the biases.

    The weight error e_w = DQ(W_q) - W_fp32 is deterministic; its contribution to a
    site's output error is e_act-independent and accumulates COHERENTLY across
    denoising steps (phase drift). The systematic part E[x] @ e_w^T is a constant
    per output channel, computed from the spy feeds, and added to the quantized
    int32 bias initializer (grid is fine enough that this is exact for fp32
    purposes). Zero runtime cost: same nodes, same fusion.
    """
    import onnx
    import onnxruntime as ort
    from onnx import TensorProto, helper, numpy_helper

    assert_headroom(2.2)
    evidence_dir = args.evidence_dir or default_evidence(args.model)
    quant = quantized_nodes_report(evidence_dir)
    v11 = onnx.load(os.path.join(evidence_dir, args.int8_name))
    fp32 = onnx.load(os.path.join(evidence_dir, args.fp32_name))
    fp32_inits = {i.name: numpy_helper.to_array(i) for i in fp32.graph.initializer}
    fp32_by_name = {n.name: n for n in fp32.graph.node}

    # expose each site's pre-Q input tensor (exact fp32 input, same walk as build)
    expose = []
    for node_name in quant:
        node = next(n for n in v11.graph.node if n.name == node_name)
        t0, _factor = site_orig_fp32_input(v11, node)
        expose.append(t0)
    _add_graph_outputs(v11, expose)
    tmp = os.path.join(evidence_dir, "_tmp_dc_probe.onnx")
    onnx.save(v11, tmp)
    probe = _sess(tmp, opt_all=False)
    os.remove(tmp)

    feeds_dir = os.path.join(evidence_dir, "calib_feeds")
    feeds = sorted(p for p in os.listdir(feeds_dir) if p.endswith(".npz"))
    input_names = {i.name for i in probe.get_inputs()}
    sums = {t: None for t in expose}
    counts = {t: 0 for t in expose}
    for fi, fname in enumerate(feeds):
        with np.load(os.path.join(feeds_dir, fname)) as z:
            feed = {k: z[k] for k in z.files if k in input_names}
        outs = probe.run(expose, feed)
        for t, o in zip(expose, outs):
            o2 = o.astype(np.float64).reshape(-1, o.shape[-1]).sum(axis=0)
            sums[t] = o2 if sums[t] is None else sums[t] + o2
            counts[t] += o.reshape(-1, o.shape[-1]).shape[0]
        if fi % 20 == 0:
            print(f"  mean-activation pass feed {fi + 1}/{len(feeds)}", flush=True)
    del probe

    mean_x = {t: (sums[t] / counts[t]).astype(np.float64) for t in expose}
    rows_meta_by_site = {}
    meta_path = os.path.join(evidence_dir, args.int8_name.replace(".onnx", "_meta.json"))
    if os.path.exists(meta_path):
        with open(meta_path) as f:
            imeta = json.load(f)
        if "selection" in imeta:
            sel = json.load(open(imeta["selection"]))
            with open(os.path.join(evidence_dir, "quant_scales.json")) as f:
                n2s = json.load(f)["node_to_site_map"]
            s2n = {site: node for node, site in n2s.items()}
            rows_meta_by_site = {s2n[site]: sorted(int(r) for r in rows)
                                 for site, rows in sel["channels"].items()}
            print(f"stacking on row-surgery graph: {len(rows_meta_by_site)} sites have exact rows")
    corr_report = {}
    n_zeroed_bias_nodes = 0
    for node_name, site in quant.items():
        node = next(n for n in v11.graph.node if n.name == node_name)
        fnode = fp32_by_name[node_name]
        w_true = fp32_inits[fnode.input[1]].astype(np.float64)
        # dequantized V11 weight via DQ chain (fresh map; graph not mutated yet)
        by_out = _find_nodes_by_output(v11)
        dq_w = v11.graph.node[by_out[node.input[1]]]
        wq = numpy_helper.to_array(next(i for i in v11.graph.initializer if i.name == dq_w.input[0])).astype(np.float64)
        ws = numpy_helper.to_array(next(i for i in v11.graph.initializer if i.name == dq_w.input[1])).astype(np.float64)
        e_w = w_true - wq * ws.reshape(-1, 1)  # [N, K]; corr must CANCEL x@e_w, so use W_true - W_q
        t0, factor = site_orig_fp32_input(v11, node)
        mx = mean_x[t0]
        if factor is not None:
            mx = mx * np.asarray(factor, np.float64)
        corr = (mx[None, :] @ e_w.T).ravel().astype(np.float32)  # [N]
        # stacking on a V10 row-surgery graph: selected rows have exact fp32
        # residuals (bias rows zeroed) — no DC error exists there; leave them at 0
        rows_meta = rows_meta_by_site.get(node_name)  # per_site_rows keys are node names
        if rows_meta:
            corr[np.asarray(sorted(rows_meta), dtype=int)] = 0.0
        # fold into the int32 quantized bias: bias_eff = (bq - zp) * scale; add corr/scale
        if len(node.input) > 2 and node.input[2]:
            dq_b = v11.graph.node[by_out[node.input[2]]]
            assert dq_b.op_type == "DequantizeLinear"
            bq = numpy_helper.to_array(next(i for i in v11.graph.initializer if i.name == dq_b.input[0]))
            b_scale = numpy_helper.to_array(next(i for i in v11.graph.initializer if i.name == dq_b.input[1])).astype(np.float64)
            b_zp = numpy_helper.to_array(next(i for i in v11.graph.initializer if i.name == dq_b.input[2])).astype(np.float64)
            assert np.all(b_zp == 0)
            bq_new = bq.astype(np.float64) + (corr.astype(np.float64) / b_scale)
            new_bq = np.rint(bq_new).astype(np.dtype(bq.dtype))
            err = float(np.abs((new_bq - bq.astype(np.float64)) * b_scale - corr).max())
            _replace_initializer(v11, dq_b.input[0], new_bq)
            corr_report[site] = {"bias_repr_absmax": float(np.abs(corr).max()),
                                 "bias_int32_round_err": err}
            n_zeroed_bias_nodes += 1
    out_path = os.path.join(evidence_dir, args.suffix)
    onnx.save(v11, out_path)
    meta = {
        "base": args.int8_name,
        "correction": "bias[c] += E[x] @ (DQ(Wq) - W)[c, :] from 80 spy feeds (DC of weight error)",
        "sites": n_zeroed_bias_nodes,
        "per_site": corr_report,
    }
    with open(os.path.join(evidence_dir, args.suffix.replace(".onnx", "_meta.json")), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"V11 saved -> {out_path} ({os.path.getsize(out_path) / 1e6:.0f}MB), "
          f"{n_zeroed_bias_nodes} sites DC-corrected")
    top = sorted(corr_report.items(), key=lambda kv: -kv[1]["bias_repr_absmax"])[:8]
    for s_name, d in top:
        print(f"  {s_name:60s} bias_corr_absmax={d['bias_repr_absmax']:.4f} "
              f"int32_round_err={d['bias_int32_round_err']:.2e}")


def quantized_nodes_report(evidence_dir):
    import re

    with open(os.path.join(evidence_dir, "quant_scales.json")) as f:
        node_to_site = json.load(f)["node_to_site_map"]
    pat = re.compile(r"qkv|linear1|linear2")
    return {n: s for n, s in node_to_site.items() if pat.search(s)}


def main():
    args = parse_args()
    if args.cmd == "build":
        if args.selection is None:
            args.selection = os.path.join(default_evidence(args.model), "contact_aware", "selection.json")
        cmd_build(args)
    elif args.cmd == "build-dc":
        cmd_build_dc(args)
    else:
        cmd_verify(args)


if __name__ == "__main__":
    main()
