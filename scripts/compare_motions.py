# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare two motion NPZs written by scripts/generate.py."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from ardy.evaluation import compare_motions, evaluate_thresholds

THRESHOLD_ARGUMENTS = {
    "min_motion_cosine": "motion_cosine",
    "max_root_final_error": "root_final_error_m",
    "max_joint_mean_error": "joint_mean_error_m",
    "min_foot_contact_agreement": "foot_contact_agreement",
    "max_added_foot_sliding": "added_foot_sliding_m_per_frame",
    "max_relative_jitter_increase": "relative_temporal_jitter_increase",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path, help="Reference motion NPZ.")
    parser.add_argument("candidate", type=Path, help="Candidate motion NPZ.")
    parser.add_argument("--reference-qpos", type=Path, help="Optional reference qpos CSV.")
    parser.add_argument("--candidate-qpos", type=Path, help="Optional candidate qpos CSV.")
    parser.add_argument(
        "--foot-joint-indices",
        type=lambda value: [int(index) for index in value.split(",")],
        help="Comma-separated posed-joint indices matching the foot_contacts channels.",
    )
    parser.add_argument("--contact-threshold", type=float, default=0.5)
    parser.add_argument("--output", type=Path, help="Also write the JSON result to this path.")
    parser.add_argument("--min-motion-cosine", type=float)
    parser.add_argument("--max-root-final-error", type=float)
    parser.add_argument("--max-joint-mean-error", type=float)
    parser.add_argument("--min-foot-contact-agreement", type=float)
    parser.add_argument("--max-added-foot-sliding", type=float)
    parser.add_argument("--max-relative-jitter-increase", type=float)
    parser.add_argument(
        "--cadence-ratio-range",
        help="Two-sided gate for cadence_ratio, e.g. '0.8:1.25' (requires fps in both npzs).",
    )
    parser.add_argument(
        "--energy-ratio-range",
        help="Two-sided gate for joint_energy_ratio, e.g. '0.8:1.25' (requires fps in both npzs).",
    )
    parser.add_argument(
        "--max-root-path-deviation",
        type=float,
        help="Gate on arc-length-resampled root path deviation in meters (phase-robust).",
    )
    parser.add_argument(
        "--min-max-contact-cross-agreement",
        type=float,
        help="Gate on best contact agreement within ±4 frames of shift (phase-robust).",
    )
    return parser.parse_args()


def load_npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as data:
        out: dict[str, np.ndarray] = {}
        for key in data.files:
            arr = np.asarray(data[key])
            # Tolerate gate-driver artifacts that carry a leading batch dim:
            # generate.py writes [T, J, 3]; (1, T, J, 3) means the same motion.
            if arr.ndim >= 2 and arr.shape[0] == 1:
                arr = arr[0]
            out[key] = arr
        return out


def main() -> int:
    args = parse_args()
    reference_qpos = np.loadtxt(args.reference_qpos, delimiter=",") if args.reference_qpos else None
    candidate_qpos = np.loadtxt(args.candidate_qpos, delimiter=",") if args.candidate_qpos else None
    metrics = compare_motions(
        load_npz(args.reference),
        load_npz(args.candidate),
        foot_joint_indices=args.foot_joint_indices,
        contact_threshold=args.contact_threshold,
        reference_qpos=reference_qpos,
        candidate_qpos=candidate_qpos,
    )
    thresholds = {
        metric_name: getattr(args, argument_name)
        for argument_name, metric_name in THRESHOLD_ARGUMENTS.items()
        if getattr(args, argument_name) is not None
    }
    result: dict[str, object] = {"metrics": metrics}

    def parse_range(text: str | None) -> tuple[float, float] | None:
        if not text:
            return None
        lo, hi = (float(part) for part in text.split(":"))
        return (min(lo, hi), max(lo, hi))

    range_thresholds = {}
    for metric_name, text in (
        ("cadence_ratio", args.cadence_ratio_range),
        ("joint_energy_ratio", args.energy_ratio_range),
    ):
        bounds = parse_range(text)
        if bounds is not None:
            range_thresholds[metric_name] = bounds
    gate = evaluate_thresholds(metrics, thresholds, range_thresholds or None)
    if range_thresholds:
        result["range_thresholds"] = {
            name: {"range": list(bounds)} for name, bounds in range_thresholds.items()
        }
        gate["range_failures"] = gate.get("range_failures", [])
    result["gate"] = gate

    rendered = json.dumps(result, indent=2, sort_keys=True)
    print(rendered)
    if args.output:
        args.output.write_text(rendered + "\n", encoding="utf-8")
    return 1 if thresholds and not result["gate"]["passed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
