# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Build a local, token-free LLM2Vec text-encoder directory for ARDY.

Upstream loads ``McGill-NLP/LLM2Vec-Meta-Llama-3-8B-Instruct-mntp`` whose
adapter_config points at the **gated** ``meta-llama/Meta-Llama-3-8B-Instruct``
base. On machines without an accepted-Llama HF token that path dead-ends.

Why manual LoRA merge (not PEFT): the McGill adapters were saved against the
``LlamaEncoderModel`` wrapper, so their tensors are named
``base_model.model.layers.N.<mod>.*`` while a PeftModel around
``LlamaForCausalLM`` expects ``base_model.model.model.layers.N.<mod>.*``.
``PeftModel.from_pretrained`` then silently attaches an EMPTY adapter set
("Found missing adapter keys" warning) and ``merge_and_unload`` is an identity
operation — a wrong encoder that looks like a success. This script applies the
LoRA deltas itself, in the adapter's fp32 then cast to the base dtype exactly
like peft's merge path, and writes a per-module verification report so a silent
no-op merge cannot happen again.

Both adapters are merged (MNTP and supervised). Upstream keeps the supervised
one as a live LoRA; merging is the same linear map up to float rounding and
removes a whole class of runtime key-mismatch failures. Loads become
``peft_model_name_or_path=None``.

The base build comes from ``--base-file`` (a single-file safetensors build of
Llama-3-8B-Instruct; use the ungated NousResearch mirror for a token-free
base — byte-identical to the gated release). Output is written as sharded
safetensors + index next to it, matching the layout transformers expects.

Example:
    python scripts/setup_text_encoder_local.py \
        --build-dir ~/text_encoders/McGill-NLP/LLM2Vec-Meta-Llama-3-8B-Instruct-mntp \
        --base-file <15GB base model.safetensors> --fetch-missing
"""

import argparse
import collections
import glob
import json
import math
import os
import re
import sys

MNTP_REPO = "McGill-NLP/LLM2Vec-Meta-Llama-3-8B-Instruct-mntp"
SUPERVISED_REPO = "McGill-NLP/LLM2Vec-Meta-Llama-3-8B-Instruct-mntp-supervised"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--build-dir",
        default=os.path.join(
            os.environ.get("TEXT_ENCODERS_DIR", ""),
            MNTP_REPO,
        ),
        help="Build directory (default $TEXT_ENCODERS_DIR/<mntp repo name>).",
    )
    parser.add_argument(
        "--base-file",
        default=None,
        help="Single-file safetensors base build (Llama-3-8B-Instruct).",
    )
    parser.add_argument(
        "--base-dir",
        default=None,
        help="Sharded snapshot dir (model-*.safetensors + index.json) to use as base.",
    )
    parser.add_argument(
        "--download-base",
        action="store_true",
        help="Snapshot the ungated NousResearch mirror and use its shards as the base.",
    )
    parser.add_argument(
        "--adapters-dir",
        default=os.environ.get("TEXT_ENCODERS_DIR", ""),
        help="Directory whose <org>/<repo>/ subfolders hold the two adapters "
        "(default $TEXT_ENCODERS_DIR).",
    )
    parser.add_argument("--dtype", default="bfloat16", choices=("bfloat16", "float16"))
    parser.add_argument(
        "--fetch-missing",
        action="store_true",
        help="snapshot_download any missing adapter repo (adapters are ungated; MIT).",
    )
    return parser.parse_args()


def load_adapter(adapters_dir, repo):
    """Return ({module_path: (A, B)}, scaling) for an adapter repo.

    Adapter tensors are named ``base_model.model.<module_path>.lora_A.weight``
    (saved against the LlamaEncoderModel PeftModel); <module_path> is exactly
    the base model's ``model.<module_path>.weight`` minus its prefixes/suffix.
    """
    from safetensors.torch import load_file

    repo_dir = os.path.join(adapters_dir, repo)
    config = json.load(open(os.path.join(repo_dir, "adapter_config.json")))
    r = config["r"]
    alpha = config["lora_alpha"]
    if config.get("rank_pattern") or config.get("alpha_pattern"):
        sys.exit(f"error: {repo} uses rank/alpha patterns; extend this script")
    scaling = alpha / r
    raw = load_file(os.path.join(repo_dir, "adapter_model.safetensors"))
    modules = {}
    for name, tensor in raw.items():
        stem, kind = name.rsplit(".lora_", 1)  # kind: "A.weight" / "B.weight"
        module_path = stem.removeprefix("base_model.model.")
        side = "A" if kind.startswith("A") else "B"
        a, b = modules.get(module_path, (None, None))
        modules[module_path] = (tensor if side == "A" else a, tensor if side == "B" else b)
    print(f"adapter {repo}: r={r} alpha={alpha} scaling={scaling} modules={len(modules)}")
    return modules, scaling


def open_base(base_arg):
    """Return (keys, get_tensor, close) for a single-file or sharded base."""
    from safetensors import safe_open

    if os.path.isfile(base_arg):
        handle = safe_open(base_arg, framework="pt", device="cpu")
        keys = list(handle.keys())
        return keys, handle.get_tensor, lambda: None  # safetensors closes on GC

    index_path = os.path.join(base_arg, "model.safetensors.index.json")
    weight_map = json.load(open(index_path))["weight_map"]
    handles = {}

    def get_tensor(key):
        shard = weight_map[key]
        if shard not in handles:
            handles[shard] = safe_open(os.path.join(base_arg, shard), framework="pt", device="cpu")
        return handles[shard].get_tensor(key)

    def close():
        handles.clear()  # safe_open has no close(); release for GC

    return list(weight_map.keys()), get_tensor, close


BASE_WEIGHT_RE = re.compile(r"^model\..*\.weight$")


def module_path_of(key):
    """model.layers.0.self_attn.q_proj.weight -> layers.0.self_attn.q_proj"""
    if not BASE_WEIGHT_RE.match(key):
        return None
    return key.removeprefix("model.").removesuffix(".weight")


def merge_base(base_arg, adapters, out_dir, dtype):
    """Stream-merge both adapters into sharded output shards."""
    import torch
    from safetensors.torch import save_file

    stats = collections.defaultdict(float)
    touched = collections.Counter()

    keys, get_tensor, close_base = open_base(base_arg)
    try:
        n_total = len(keys)
        # Shard the output in ~8GB chunks so peak RAM stays bounded on 16GB machines.
        shard_cap = 8_000_000_000  # param-bytes budget per output shard
        shard_index, cur, cur_bytes = [], [], 0
        total_size = 0
        for key in keys:
            t = get_tensor(key)
            nbytes = t.numel() * t.element_size()
            total_size += nbytes
            del t
            if cur and cur_bytes + nbytes > shard_cap:
                shard_index.append(cur)
                cur, cur_bytes = [], 0
            cur.append(key)
            cur_bytes += nbytes
        if cur:
            shard_index.append(cur)

        os.makedirs(out_dir, exist_ok=True)
        n_shards = len(shard_index)
        index_map = {}
        for shard_pos, shard_key_list in enumerate(shard_index, start=1):
            shard_name = f"model-{shard_pos:05d}-of-{n_shards:05d}.safetensors"
            tensors = {}
            for key in shard_key_list:
                tensor = get_tensor(key)
                module_path = module_path_of(key)
                delta = None
                if module_path is not None:
                    for modules, scaling in adapters:
                        pair = modules.get(module_path)
                        if pair is not None and pair[0] is not None and pair[1] is not None:
                            a = pair[0].float()
                            b = pair[1].float()
                            if a.shape[1] != tensor.shape[1] or b.shape[0] != tensor.shape[0]:
                                sys.exit(
                                    f"error: adapter shape mismatch for {module_path}: "
                                    f"A{tuple(a.shape)} B{tuple(b.shape)} vs W{tuple(tensor.shape)}"
                                )
                            d = (b @ a) * scaling
                            delta = d if delta is None else delta + d
                if delta is not None:
                    merged = (tensor.float() + delta).to(dtype)
                    diff = (merged.float() - tensor.float()).abs().max().item()
                    stats[module_path] = max(stats[module_path], diff)
                    touched[module_path] += 1
                    tensors[key] = merged
                else:
                    if tensor.dtype != dtype:
                        tensor = tensor.to(dtype)
                    tensors[key] = tensor
            save_file(tensors, os.path.join(out_dir, shard_name), metadata={"format": "pt"})
            for key in shard_key_list:
                index_map[key] = shard_name
            print(f"wrote {shard_name}: {len(shard_key_list)} tensors")
            tensors.clear()
    finally:
        close_base()

    return index_map, stats, touched, n_total, total_size


def main():
    args = parse_args()
    if not args.build_dir:
        sys.exit("error: pass --build-dir or set TEXT_ENCODERS_DIR")
    build_dir = os.path.abspath(os.path.expanduser(args.build_dir))
    adapters_dir = os.path.abspath(os.path.expanduser(args.adapters_dir))

    import torch  # noqa: F401  (framework registration for safetensors)

    dtype = getattr(torch, args.dtype)
    for repo in (MNTP_REPO, SUPERVISED_REPO):
        p = os.path.join(adapters_dir, repo, "adapter_model.safetensors")
        if not os.path.exists(p):
            if not args.fetch_missing:
                sys.exit(f"error: adapter missing: {p} (pass --fetch-missing to download it)")
            from huggingface_hub import snapshot_download

            print(f"fetching adapter {repo} ...")
            snapshot_download(repo, local_dir=os.path.join(adapters_dir, repo))
    adapters = [load_adapter(adapters_dir, repo) for repo in (MNTP_REPO, SUPERVISED_REPO)]

    base_arg = args.base_file or args.base_dir
    if base_arg is None:
        sys.exit("error: pass --base-file (single file) or --base-dir (sharded snapshot)")
    base_arg = os.path.abspath(base_arg)
    print(f"base: {base_arg}")
    single_file_base = os.path.isfile(base_arg)

    # Only a single-file base that lives inside build_dir needs stashing aside
    # (the output shards would otherwise collide with it).
    base_stash = None
    if single_file_base and os.path.dirname(base_arg) == build_dir:
        base_stash = base_arg + ".base"
        if os.path.exists(base_arg):
            os.rename(base_arg, base_stash)
        base_arg = base_stash
    try:
        index_map, stats, touched, n_total, total_size = merge_base(base_arg, adapters, build_dir, dtype)
    except Exception:
        if base_stash and os.path.exists(base_stash):
            os.rename(base_stash, base_arg)
        raise

    index = {"metadata": {"total_size": total_size, "format": "pt"}, "weight_map": index_map}
    with open(os.path.join(build_dir, "model.safetensors.index.json"), "w") as fh:
        json.dump(index, fh, indent=2)

    report = {
        "modules_max_abs_delta": {k: float(v) for k, v in sorted(stats.items())},
        "modules_touched": dict(touched),
        "total_tensors": n_total,
        "dtype": args.dtype,
        "adapters": [MNTP_REPO, SUPERVISED_REPO],
        "scaling_note": "manual merge: W += (B@A) * (alpha/r), fp32 delta cast to base dtype",
    }
    with open(os.path.join(build_dir, "merge_report.json"), "w") as fh:
        json.dump(report, fh, indent=2)

    zero = [k for k, v in stats.items() if v == 0.0]
    if zero or not stats:
        if base_stash and os.path.exists(base_stash):
            os.rename(base_stash, base_arg)
        sys.exit(
            f"error: merge failed ({len(stats)} modules matched, {len(zero)} zero-delta); "
            f"adapter key mapping is wrong — refusing to ship"
        )
    if base_stash and os.path.exists(base_stash):
        os.remove(base_stash)
    print(f"\nverified: {len(stats)} LoRA-target modules all have nonzero deltas; "
          f"report at {os.path.join(build_dir, 'merge_report.json')}")


if __name__ == "__main__":
    main()
