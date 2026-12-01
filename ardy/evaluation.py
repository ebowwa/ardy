# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Deterministic metrics for comparing generated motion outputs."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np


def _array(motion: Mapping[str, object], key: str, ndim: int) -> np.ndarray:
    if key not in motion:
        raise ValueError(f"Motion is missing required array {key!r}.")
    value = np.asarray(motion[key], dtype=np.float64)
    if value.ndim != ndim:
        raise ValueError(f"{key!r} must have {ndim} dimensions, got shape {value.shape}.")
    if not np.isfinite(value).all():
        raise ValueError(f"{key!r} contains non-finite values.")
    return value


def _matching_arrays(
    reference: Mapping[str, object],
    candidate: Mapping[str, object],
    key: str,
    ndim: int,
) -> tuple[np.ndarray, np.ndarray]:
    ref = _array(reference, key, ndim)
    cand = _array(candidate, key, ndim)
    if ref.shape != cand.shape:
        raise ValueError(f"{key!r} shapes differ: reference {ref.shape}, candidate {cand.shape}.")
    return ref, cand


def cosine_similarity(reference: np.ndarray, candidate: np.ndarray) -> float:
    """Return flattened cosine similarity with defined behavior for zero vectors."""
    ref = np.asarray(reference, dtype=np.float64).reshape(-1)
    cand = np.asarray(candidate, dtype=np.float64).reshape(-1)
    if ref.shape != cand.shape:
        raise ValueError(f"Array shapes differ: reference {ref.shape}, candidate {cand.shape}.")
    ref_norm = np.linalg.norm(ref)
    cand_norm = np.linalg.norm(cand)
    if ref_norm == 0.0 or cand_norm == 0.0:
        return 1.0 if ref_norm == cand_norm else 0.0
    return float(np.dot(ref, cand) / (ref_norm * cand_norm))


def _jerk_rms(posed_joints: np.ndarray) -> float:
    if posed_joints.shape[0] < 4:
        return 0.0
    jerk = np.diff(posed_joints, n=3, axis=0)
    return float(np.sqrt(np.mean(np.square(jerk))))


def _joint_speed_rms(posed_joints: np.ndarray, fps: float) -> float:
    if posed_joints.shape[0] < 2 or fps <= 0:
        return 0.0
    speed = np.linalg.norm(np.diff(posed_joints, axis=0), axis=-1)
    return float(np.sqrt(np.mean(np.square(speed))) * fps)


def _contact_onsets_per_second(contacts: np.ndarray, fps: float, contact_threshold: float) -> float:
    binary = contacts >= contact_threshold
    onsets = int(np.count_nonzero(binary[1:] & ~binary[:-1]))
    duration_s = contacts.shape[0] / fps
    return float(onsets / duration_s) if duration_s > 0 else 0.0


def _root_path_speed(root: np.ndarray, fps: float) -> float:
    if root.shape[0] < 2 or fps <= 0:
        return 0.0
    steps = np.linalg.norm(np.diff(root, axis=0), axis=-1)
    duration_s = root.shape[0] / fps
    return float(steps.sum() / duration_s)


def _root_path_deviation(ref_root: np.ndarray, cand_root: np.ndarray, samples: int = 128) -> float:
    """Mean distance between the two root paths resampled by arc length.

    Arc-length parameterization removes pure timing/phase differences along the
    path, so this measures whether the candidate walks through the same places,
    independent of when it gets there.
    """

    def resample(path: np.ndarray) -> np.ndarray:
        if path.shape[0] < 2:
            return np.repeat(path, samples, axis=0)[:samples]
        cumulative = np.concatenate(
            [[0.0], np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=-1))]
        )
        total = cumulative[-1]
        if total <= 0:
            return np.repeat(path[:1], samples, axis=0)
        targets = np.linspace(0.0, total, samples)
        idx = np.clip(np.searchsorted(cumulative, targets, side="right") - 1, 0, path.shape[0] - 2)
        segment = cumulative[idx + 1] - cumulative[idx]
        fraction = np.divide(
            targets - cumulative[idx], segment, out=np.zeros_like(targets), where=segment > 0
        )
        return path[idx] + (path[idx + 1] - path[idx]) * fraction[:, None]

    ref_resampled = resample(ref_root)
    cand_resampled = resample(cand_root)
    return float(np.mean(np.linalg.norm(ref_resampled - cand_resampled, axis=-1)))


def _max_contact_cross_agreement(
    ref_binary: np.ndarray, cand_binary: np.ndarray, max_lag: int = 4
) -> float:
    """Mean over contact channels of the best frame-aligned agreement within ±max_lag.

    Phase-robust contact comparison: a walk whose contacts match after a small
    time shift still scores high, while different gaits score low.
    """
    n = ref_binary.shape[0]
    agreements = []
    for channel in range(ref_binary.shape[1]):
        ref = ref_binary[:, channel].astype(bool)
        cand = cand_binary[:, channel].astype(bool)
        best = 0.0
        for lag in range(-max_lag, max_lag + 1):
            lo = max(0, lag)
            hi = min(n, n + lag)
            if hi <= lo:
                continue
            best = max(best, float(np.mean(ref[lo:hi] == cand[lo - lag : hi - lag])))
        agreements.append(best)
    return float(np.mean(agreements))


def _contact_sliding(
    posed_joints: np.ndarray,
    contacts: np.ndarray,
    foot_joint_indices: Sequence[int],
    contact_threshold: float,
) -> float:
    if len(foot_joint_indices) != contacts.shape[1]:
        raise ValueError(
            "The number of foot joint indices must match the foot-contact channels: "
            f"{len(foot_joint_indices)} != {contacts.shape[1]}."
        )
    if not foot_joint_indices:
        raise ValueError("At least one foot joint index is required to measure sliding.")
    if min(foot_joint_indices) < 0 or max(foot_joint_indices) >= posed_joints.shape[1]:
        raise ValueError(f"Foot joint indices are outside the posed-joint range [0, {posed_joints.shape[1]}).")

    feet = posed_joints[:, foot_joint_indices, :]
    displacement = np.linalg.norm(np.diff(feet, axis=0), axis=-1)
    in_contact = (contacts[:-1] >= contact_threshold) & (contacts[1:] >= contact_threshold)
    return float(displacement[in_contact].mean()) if in_contact.any() else 0.0


def compare_motions(
    reference: Mapping[str, object],
    candidate: Mapping[str, object],
    *,
    foot_joint_indices: Sequence[int] | None = None,
    contact_threshold: float = 0.5,
    reference_qpos: np.ndarray | None = None,
    candidate_qpos: np.ndarray | None = None,
) -> dict[str, float]:
    """Compare two decoded ARDY motion dictionaries.

    Required arrays use the format written by ``scripts/generate.py``:
    ``posed_joints`` is ``[T, J, 3]`` and ``root_positions`` is ``[T, 3]``.
    Contact metrics are included when both motions contain ``foot_contacts``.
    Foot sliding additionally requires one joint index for each contact channel.
    """
    ref_joints, cand_joints = _matching_arrays(reference, candidate, "posed_joints", 3)
    ref_root, cand_root = _matching_arrays(reference, candidate, "root_positions", 2)
    if ref_joints.shape[0] == 0:
        raise ValueError("Motions must contain at least one frame.")
    if ref_joints.shape[1] == 0:
        raise ValueError("posed_joints must contain at least one joint.")
    if ref_joints.shape[2] != 3 or ref_root.shape[1] != 3:
        raise ValueError("posed_joints and root_positions must use three-dimensional positions.")
    if ref_joints.shape[0] != ref_root.shape[0]:
        raise ValueError("posed_joints and root_positions must have the same frame count.")
    if not 0.0 <= contact_threshold <= 1.0:
        raise ValueError(f"contact_threshold must be in [0, 1], got {contact_threshold}.")

    joint_distance = np.linalg.norm(cand_joints - ref_joints, axis=-1)
    root_distance = np.linalg.norm(cand_root - ref_root, axis=-1)
    ref_jitter = _jerk_rms(ref_joints)
    cand_jitter = _jerk_rms(cand_joints)
    jitter_denominator = max(ref_jitter, np.finfo(np.float64).eps)

    metrics = {
        "motion_cosine": cosine_similarity(ref_joints, cand_joints),
        "root_final_error_m": float(root_distance[-1]),
        "root_mean_error_m": float(root_distance.mean()),
        "joint_mean_error_m": float(joint_distance.mean()),
        "joint_max_error_m": float(joint_distance.max()),
        "reference_temporal_jitter": ref_jitter,
        "candidate_temporal_jitter": cand_jitter,
        "relative_temporal_jitter_increase": float((cand_jitter - ref_jitter) / jitter_denominator),
    }

    has_ref_contacts = "foot_contacts" in reference
    has_cand_contacts = "foot_contacts" in candidate
    if has_ref_contacts != has_cand_contacts:
        raise ValueError("foot_contacts must be present in both motions or neither motion.")
    if has_ref_contacts:
        ref_contacts, cand_contacts = _matching_arrays(reference, candidate, "foot_contacts", 2)
        if ref_contacts.shape[0] != ref_joints.shape[0]:
            raise ValueError("foot_contacts and posed_joints must have the same frame count.")
        ref_binary = ref_contacts >= contact_threshold
        cand_binary = cand_contacts >= contact_threshold
        metrics["foot_contact_agreement"] = float(np.mean(ref_binary == cand_binary))
        if foot_joint_indices is not None:
            ref_sliding = _contact_sliding(ref_joints, ref_contacts, foot_joint_indices, contact_threshold)
            cand_sliding = _contact_sliding(cand_joints, cand_contacts, foot_joint_indices, contact_threshold)
            metrics.update(
                {
                    "reference_foot_sliding_m_per_frame": ref_sliding,
                    "candidate_foot_sliding_m_per_frame": cand_sliding,
                    "added_foot_sliding_m_per_frame": cand_sliding - ref_sliding,
                }
            )

    if (reference_qpos is None) != (candidate_qpos is None):
        raise ValueError("reference_qpos and candidate_qpos must be provided together.")
    if reference_qpos is not None:
        ref_qpos = np.asarray(reference_qpos, dtype=np.float64)
        cand_qpos = np.asarray(candidate_qpos, dtype=np.float64)
        if ref_qpos.shape != cand_qpos.shape:
            raise ValueError(f"qpos shapes differ: reference {ref_qpos.shape}, candidate {cand_qpos.shape}.")
        if not np.isfinite(ref_qpos).all() or not np.isfinite(cand_qpos).all():
            raise ValueError("qpos contains non-finite values.")
        qpos_error = cand_qpos - ref_qpos
        metrics.update(
            {
                "qpos_mae": float(np.mean(np.abs(qpos_error))),
                "qpos_rmse": float(np.sqrt(np.mean(np.square(qpos_error)))),
                "qpos_max_abs_error": float(np.max(np.abs(qpos_error))),
            }
        )

    # Gait-similarity metrics: phase-robust comparison of HOW the candidate walks
    # (cadence, energy, path shape, contact timing within tolerance), as opposed to
    # the frame-aligned metrics above. Present when both motions carry fps and the
    # frame counts match; contact-timing metrics also need foot_contacts.
    ref_fps = float(np.asarray(reference.get("fps", 0.0)).reshape(-1)[0]) if "fps" in reference else 0.0
    cand_fps = float(np.asarray(candidate.get("fps", 0.0)).reshape(-1)[0]) if "fps" in candidate else 0.0
    if ref_fps > 0 and cand_fps > 0 and ref_joints.shape == cand_joints.shape:
        ref_energy = _joint_speed_rms(ref_joints, ref_fps)
        cand_energy = _joint_speed_rms(cand_joints, cand_fps)
        energy_denominator = max(ref_energy, np.finfo(np.float64).eps)
        metrics["joint_energy_ratio"] = float(cand_energy / energy_denominator)
        metrics["root_path_speed_ratio"] = float(
            np.divide(
                _root_path_speed(cand_root, cand_fps),
                _root_path_speed(ref_root, ref_fps),
                out=np.zeros(1, dtype=np.float64),
                where=_root_path_speed(ref_root, ref_fps) > 0,
            )[0]
        )
        metrics["root_path_deviation_m"] = _root_path_deviation(ref_root, cand_root)
        if has_ref_contacts and ref_fps == cand_fps:
            ref_binary = ref_contacts >= contact_threshold
            cand_binary = cand_contacts >= contact_threshold
            metrics["max_contact_cross_agreement"] = _max_contact_cross_agreement(
                ref_binary, cand_binary, max_lag=4
            )
            metrics["cadence_ratio"] = float(
                np.divide(
                    _contact_onsets_per_second(cand_contacts, cand_fps, contact_threshold),
                    _contact_onsets_per_second(ref_contacts, ref_fps, contact_threshold),
                    out=np.zeros(1, dtype=np.float64),
                    where=_contact_onsets_per_second(ref_contacts, ref_fps, contact_threshold) > 0,
                )[0]
            )

    return metrics


def evaluate_thresholds(
    metrics: Mapping[str, float],
    thresholds: Mapping[str, float],
    range_thresholds: Mapping[str, tuple[float, float]] | None = None,
) -> dict[str, object]:
    """Evaluate upper bounds, except cosine/contact metrics which are lower bounds.

    ``range_thresholds`` entries are two-sided (value must lie within [lo, hi]);
    designed for ratio metrics such as cadence_ratio where both too-fast and
    too-slow gaits are failures.
    """
    lower_bound_metrics = {"motion_cosine", "foot_contact_agreement"}
    missing = sorted(set(thresholds) - set(metrics))
    if missing:
        raise ValueError(f"Thresholds reference unavailable metrics: {', '.join(missing)}.")
    range_missing = sorted(set(range_thresholds or {}) - set(metrics))
    if range_missing:
        raise ValueError(f"Range thresholds reference unavailable metrics: {', '.join(range_missing)}.")

    failures = []
    for name, threshold in thresholds.items():
        value = metrics[name]
        failed = value < threshold if name in lower_bound_metrics else value > threshold
        if failed:
            failures.append({"metric": name, "value": value, "threshold": threshold})
    range_failures = []
    for name, bounds in (range_thresholds or {}).items():
        value = metrics[name]
        lo, hi = sorted(bounds)
        if not lo <= value <= hi:
            range_failures.append({"metric": name, "value": value, "range": [lo, hi]})
    passed = not failures and not range_failures
    return {
        "passed": passed,
        "failures": failures,
        "range_failures": range_failures,
    }
