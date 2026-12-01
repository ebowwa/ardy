# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest

from ardy.evaluation import compare_motions, cosine_similarity, evaluate_thresholds
from scripts import compare_motions as compare_cli


def motion(num_frames=5):
    root = np.zeros((num_frames, 3), dtype=np.float32)
    joints = np.zeros((num_frames, 2, 3), dtype=np.float32)
    contacts = np.ones((num_frames, 2), dtype=np.float32)
    return {"root_positions": root, "posed_joints": joints, "foot_contacts": contacts}


def test_identical_motion_metrics():
    sample = motion()

    metrics = compare_motions(sample, sample, foot_joint_indices=[0, 1])

    assert metrics["motion_cosine"] == 1.0
    assert metrics["root_final_error_m"] == 0.0
    assert metrics["joint_mean_error_m"] == 0.0
    assert metrics["foot_contact_agreement"] == 1.0
    assert metrics["added_foot_sliding_m_per_frame"] == 0.0
    assert metrics["relative_temporal_jitter_increase"] == 0.0


def test_known_errors_contacts_sliding_and_qpos():
    reference = motion()
    candidate = motion()
    candidate["root_positions"][:, 0] = np.arange(5)
    candidate["posed_joints"][:, 0, 0] = np.arange(5)
    candidate["foot_contacts"][:, 1] = 0.0

    metrics = compare_motions(
        reference,
        candidate,
        foot_joint_indices=[0, 1],
        reference_qpos=np.zeros((2, 2)),
        candidate_qpos=np.array([[1.0, -1.0], [2.0, -2.0]]),
    )

    assert metrics["root_final_error_m"] == 4.0
    assert metrics["joint_mean_error_m"] == 1.0
    assert metrics["foot_contact_agreement"] == 0.5
    assert metrics["added_foot_sliding_m_per_frame"] == 1.0
    assert metrics["qpos_mae"] == 1.5
    assert metrics["qpos_rmse"] == pytest.approx(np.sqrt(2.5))
    assert metrics["qpos_max_abs_error"] == 2.0


def test_threshold_evaluation_uses_metric_direction():
    result = evaluate_thresholds(
        {"motion_cosine": 0.99, "foot_contact_agreement": 0.96, "root_final_error_m": 0.2},
        {"motion_cosine": 0.995, "foot_contact_agreement": 0.95, "root_final_error_m": 0.1},
    )

    assert not result["passed"]
    assert [failure["metric"] for failure in result["failures"]] == ["motion_cosine", "root_final_error_m"]


def test_rejects_mismatched_shapes_and_one_sided_contacts():
    with pytest.raises(ValueError, match="shapes differ"):
        compare_motions(motion(5), motion(4))

    candidate = motion()
    del candidate["foot_contacts"]
    with pytest.raises(ValueError, match="both motions"):
        compare_motions(motion(), candidate)


def test_rejects_empty_and_nonfinite_motion():
    with pytest.raises(ValueError, match="at least one frame"):
        compare_motions(motion(0), motion(0))

    candidate = motion()
    candidate["posed_joints"][0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        compare_motions(motion(), candidate)


def test_cosine_zero_vector_behavior():
    zeros = np.zeros(3)

    assert cosine_similarity(zeros, zeros) == 1.0
    assert cosine_similarity(zeros, np.ones(3)) == 0.0


def test_cli_threshold_failure_writes_json(tmp_path, monkeypatch, capsys):
    reference = motion()
    candidate = motion()
    candidate["root_positions"][-1, 0] = 0.2
    reference_path = tmp_path / "reference.npz"
    candidate_path = tmp_path / "candidate.npz"
    output_path = tmp_path / "metrics.json"
    np.savez(reference_path, **reference)
    np.savez(candidate_path, **candidate)
    monkeypatch.setattr(
        "sys.argv",
        [
            "compare_motions.py",
            str(reference_path),
            str(candidate_path),
            "--max-root-final-error",
            "0.1",
            "--output",
            str(output_path),
        ],
    )

    assert compare_cli.main() == 1
    assert '"passed": false' in capsys.readouterr().out
    assert '"root_final_error_m": 0.2' in output_path.read_text()


def _walk_motion(seed: int, fps: float = 20.0, frames: int = 40, cadence_hz: float = 1.0):
    """Synthetic walk: root moves forward, joints oscillate, square-wave contacts."""
    import numpy as np

    rng = np.random.default_rng(seed)
    t = np.arange(frames) / fps
    joints = np.zeros((frames, 6, 3))
    joints[:, :, 0] = 1.0 * t[:, None]
    joints[:, 1:, 1] = 0.05 * np.sin(2 * np.pi * cadence_hz * t)[:, None] + 0.01 * rng.standard_normal((frames, 5))
    joints[:, 1:, 2] = 0.3 + 0.1 * np.cos(2 * np.pi * cadence_hz * t)[:, None]
    root = np.zeros((frames, 3))
    root[:, 0] = 1.0 * t
    root[:, 2] = 0.9
    contact = (np.cos(2 * np.pi * cadence_hz * t)[:, None] > 0).astype(float).repeat(4, axis=1)
    return {"posed_joints": joints, "root_positions": root, "foot_contacts": contact, "fps": np.array(fps)}


def test_gait_metrics_identical_motion():
    motion = _walk_motion(seed=1)
    metrics = compare_motions(motion, motion)
    assert metrics["cadence_ratio"] == 1.0
    assert metrics["joint_energy_ratio"] == 1.0
    assert metrics["root_path_deviation_m"] == 0.0
    assert metrics["max_contact_cross_agreement"] == 1.0


def test_gait_metrics_phase_shifted_contacts_still_agree():
    motion_a = _walk_motion(seed=1)
    motion_b = _walk_motion(seed=1)
    motion_b["foot_contacts"] = np.roll(motion_b["foot_contacts"], 2, axis=0)
    motion_b["root_positions"] = np.roll(motion_b["root_positions"], 2, axis=0)
    metrics = compare_motions(motion_a, motion_b)
    assert metrics["max_contact_cross_agreement"] >= 0.9
    assert metrics["cadence_ratio"] == 1.0


def test_gait_metrics_double_cadence_detected():
    import numpy as np

    fast = _walk_motion(seed=1, cadence_hz=2.0)
    slow = _walk_motion(seed=1, cadence_hz=1.0)
    metrics = compare_motions(slow, fast)
    assert metrics["cadence_ratio"] == 2.0


def test_range_thresholds_two_sided():
    metrics = {"cadence_ratio": 1.9}
    gate = evaluate_thresholds(metrics, {}, {"cadence_ratio": (0.8, 1.25)})
    assert gate["passed"] is False
    gate = evaluate_thresholds({"cadence_ratio": 1.1}, {}, {"cadence_ratio": (0.8, 1.25)})
    assert gate["passed"] is True
