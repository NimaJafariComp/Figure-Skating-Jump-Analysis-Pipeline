#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]

TOE_ALIASES = {
    "L": ["L_Toe", "LTOE", "LMT5", "L_5th MTP Joint", "LBAL"],
    "R": ["R_Toe", "RTOE", "RMT5", "R_5th MTP Joint", "RBAL"],
}
HEEL_ALIASES = {
    "L": ["L_HEEL", "LHEL"],
    "R": ["R_HEEL", "RHEL"],
}
ANKLE_ALIASES = {
    "L": ["LANK", "L_Lateral Ankle", "L_Medial Ankle", "LANL", "LANM"],
    "R": ["RANK", "R_Lateral Ankle", "R_Medial Ankle", "RANL", "RANM"],
}
HIP_ALIASES = ["C_HIP", "PELVIS"]
HEAD_ALIASES = ["HEAD", "FHED", "Vertex", "Nasion"]
SHOULDER_L_ALIASES = ["LSHO", "L_Shoulder Joint"]
SHOULDER_R_ALIASES = ["RSHO", "R_Shoulder Joint"]
LAB_ORIGIN_ALIASES = ["LAB_ORIGIN"]
LAB_X_ALIASES = ["LAB_X"]
LAB_Y_ALIASES = ["LAB_Y"]
LAB_Z_ALIASES = ["LAB_Z"]


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description=(
            "Detect toe-pick usage from 3D mocap jumps in C3D/QTM-exported JSON. "
            "The detector is geometry-first and uses the FS-Jump3D assumption that "
            "the ground plane is normalized to z=0 when lab markers are present."
        )
    )
    ap.add_argument("inputs", nargs="+", help="One or more .c3d files, JSON exports, or directories.")
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "processing" / "toe_pick_outputs",
        help="Directory for JSON reports and optional angle visualizations.",
    )
    ap.add_argument(
        "--viz",
        action="store_true",
        help="Save a 3-view 3D diagnostic figure for each processed clip.",
    )
    ap.add_argument(
        "--window-pre",
        type=int,
        default=8,
        help="Frames before takeoff to search for toe-pick loading.",
    )
    ap.add_argument(
        "--window-post",
        type=int,
        default=2,
        help="Frames after the candidate frame to evaluate opposite-foot unloading.",
    )
    ap.add_argument(
        "--contact-mm",
        type=float,
        default=20.0,
        help="Strong toe-contact band above the foot baseline in millimeters.",
    )
    ap.add_argument(
        "--contact-mm-soft",
        type=float,
        default=30.0,
        help="Soft toe-contact band above the foot baseline in millimeters.",
    )
    ap.add_argument(
        "--max-candidate-toe-gap-mm",
        type=float,
        default=45.0,
        help="Reject toe-pick candidates whose toe is too far above the foot baseline.",
    )
    ap.add_argument(
        "--heel-lift-mm",
        type=float,
        default=35.0,
        help="Strong heel-lift threshold in millimeters.",
    )
    ap.add_argument(
        "--heel-lift-mm-soft",
        type=float,
        default=25.0,
        help="Soft heel-lift threshold in millimeters.",
    )
    ap.add_argument(
        "--other-unload-mm",
        type=float,
        default=25.0,
        help="Minimum rise of the opposite foot support to count as unloading.",
    )
    ap.add_argument(
        "--yes-threshold",
        type=float,
        default=0.62,
        help="Minimum confidence for a yes decision.",
    )
    ap.add_argument(
        "--no-threshold",
        type=float,
        default=0.42,
        help="Maximum confidence for a no decision. Scores in between are uncertain.",
    )
    return ap.parse_args()


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def _clip01(x: float) -> float:
    return max(0.0, min(1.0, x))


def _stable_name(path: Path) -> str:
    return path.name.rsplit(".", 1)[0]


def _iter_input_files(paths: Sequence[str]) -> Iterable[Path]:
    seen: set[Path] = set()
    for raw in paths:
        root = Path(raw)
        if root.is_dir():
            for path in sorted(root.rglob("*")):
                if path.suffix.lower() in {".json", ".c3d"} and path not in seen:
                    seen.add(path)
                    yield path
        elif root.is_file() and root.suffix.lower() in {".json", ".c3d"} and root not in seen:
            seen.add(root)
            yield root


def _get_marker(markers: Dict[str, np.ndarray], aliases: Sequence[str]) -> Optional[np.ndarray]:
    for name in aliases:
        arr = markers.get(name)
        if arr is not None and arr.ndim == 2 and arr.shape[1] >= 3:
            return arr[:, :3].astype(np.float32)
    return None


def _load_qtm_json(path: Path, *, parts_mode: str = "merge") -> Dict[str, Any]:
    if parts_mode not in {"merge", "legacy_first_fallback"}:
        raise ValueError(f"Unsupported QTM parts mode: {parts_mode}")
    obj = json.loads(path.read_text())
    timebase = obj.get("Timebase") or {}
    range_info = timebase.get("Range") or {}
    seq_start = int(range_info.get("Start") or 1)
    seq_end = int(range_info.get("End") or 0)
    total_frames = max(0, seq_end - seq_start + 1)
    markers: Dict[str, np.ndarray] = {}
    first_part_markers: Dict[str, np.ndarray] = {}
    for marker in obj.get("Markers", []):
        parts = marker.get("Parts") or []
        if not parts:
            continue
        marker_name = str(marker.get("Name"))
        first_values = np.asarray(parts[0].get("Values", []), dtype=np.float32)
        if first_values.ndim == 2 and first_values.shape[1] >= 3:
            first_part_markers[marker_name] = first_values[:, :3]
        if total_frames <= 0:
            total_frames = max(int((part.get("Range") or {}).get("End") or 0) for part in parts)
            seq_start = 1
        merged = np.zeros((total_frames, 3), dtype=np.float32)
        has_values = False
        for part in parts:
            values = np.asarray(part.get("Values", []), dtype=np.float32)
            if values.ndim != 2 or values.shape[1] < 3:
                continue
            part_range = part.get("Range") or {}
            part_start = int(part_range.get("Start") or seq_start)
            start_idx = max(0, part_start - seq_start)
            stop_idx = min(total_frames, start_idx + values.shape[0])
            if stop_idx <= start_idx:
                continue
            merged[start_idx:stop_idx] = values[: stop_idx - start_idx, :3]
            has_values = True
        if not has_values:
            continue
        markers[marker_name] = merged
    markers = _trim_zero_padded_markers(markers)
    source_type = "qtm_json"
    if parts_mode == "legacy_first_fallback":
        first_part_markers = _trim_zero_padded_markers(first_part_markers)
        non_lab_lengths = [len(values) for name, values in first_part_markers.items() if not name.startswith("LAB_")]
        if non_lab_lengths and min(non_lab_lengths) >= 5:
            markers = first_part_markers
            source_type = "qtm_json_legacy_first_part"
        else:
            source_type = "qtm_json_legacy_first_fallback_merge"
    fps = float(timebase.get("Frequency") or 0.0) or 60.0
    return {"markers": markers, "fps": fps, "source_type": source_type}


def _trim_zero_padded_markers(markers: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    trimmed: Dict[str, np.ndarray] = {}
    for name, arr in markers.items():
        if name.startswith("LAB_"):
            trimmed[name] = arr
            continue
        valid = np.any(arr != 0, axis=1)
        if np.any(valid):
            trimmed[name] = arr[valid]
        else:
            trimmed[name] = arr
    return trimmed


def _load_c3d(path: Path) -> Dict[str, Any]:
    try:
        import ezc3d  # type: ignore
    except ModuleNotFoundError:
        ezc3d = None
    if ezc3d is not None:
        c3d_obj = ezc3d.c3d(str(path))
        labels = [str(x).strip() for x in c3d_obj["parameters"]["POINT"]["LABELS"]["value"]]
        points = np.asarray(c3d_obj["data"]["points"], dtype=np.float32)
        fps = float(c3d_obj["header"]["points"]["frame_rate"])
        markers = {label: points[:3, i, :].T.copy() for i, label in enumerate(labels)}
        markers = _trim_zero_padded_markers(markers)
        return {"markers": markers, "fps": fps, "source_type": "c3d_ezc3d"}

    try:
        import c3d  # type: ignore
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "Reading .c3d requires `ezc3d` or `c3d`. Neither is installed in this environment. "
            "You can still run this script on the QTM-exported JSON version of the same clip."
        ) from exc

    markers_by_label: Dict[str, List[List[float]]] = {}
    with path.open("rb") as fh:
        reader = c3d.Reader(fh)
        labels = [str(label).strip() for label in reader.point_labels]
        for label in labels:
            markers_by_label[label] = []
        for _, points, _ in reader.read_frames():
            xyz = np.asarray(points[:, :3], dtype=np.float32)
            for i, label in enumerate(labels):
                markers_by_label[label].append(xyz[i].tolist())
        fps = float(reader.header.frame_rate)
    markers = {label: np.asarray(vals, dtype=np.float32) for label, vals in markers_by_label.items()}
    markers = _trim_zero_padded_markers(markers)
    return {"markers": markers, "fps": fps, "source_type": "c3d_python"}


def _load_markers(path: Path, *, qtm_parts_mode: str = "merge") -> Dict[str, Any]:
    if path.suffix.lower() == ".json":
        return _load_qtm_json(path, parts_mode=qtm_parts_mode)
    if path.suffix.lower() == ".c3d":
        return _load_c3d(path)
    raise ValueError(f"Unsupported file type: {path}")


def _infer_ground_frame(markers: Dict[str, np.ndarray]) -> Dict[str, Any]:
    lab_origin = _get_marker(markers, LAB_ORIGIN_ALIASES)
    lab_x = _get_marker(markers, LAB_X_ALIASES)
    lab_y = _get_marker(markers, LAB_Y_ALIASES)
    lab_z = _get_marker(markers, LAB_Z_ALIASES)
    if lab_origin is not None and lab_x is not None and lab_y is not None and lab_z is not None:
        origin = lab_origin[0]
        x_axis = lab_x[0] - origin
        y_axis = lab_y[0] - origin
        normal = np.cross(x_axis, y_axis)
        norm = float(np.linalg.norm(normal))
        if norm > 1e-6:
            normal = normal / norm
            if np.dot(lab_z[0] - origin, normal) < 0:
                normal = -normal
            return {
                "origin": origin.astype(np.float32),
                "normal": normal.astype(np.float32),
                "source": "lab_axes",
                "z0_assumption": True,
            }

    # Fallback: use z=0 if lab markers are missing, per FS-Jump3D convention.
    return {
        "origin": np.asarray([0.0, 0.0, 0.0], dtype=np.float32),
        "normal": np.asarray([0.0, 0.0, 1.0], dtype=np.float32),
        "source": "z0_fallback",
        "z0_assumption": True,
    }


def _signed_plane_distance(points: np.ndarray, origin: np.ndarray, normal: np.ndarray) -> np.ndarray:
    return np.dot(points - origin[None, :], normal)


def _project_to_plane(points: np.ndarray, normal: np.ndarray) -> np.ndarray:
    normal = normal.astype(np.float32)
    vertical = np.dot(points, normal[:, None]) * normal[None, :]
    return points - vertical


def _horizontal_speed(points: np.ndarray) -> np.ndarray:
    deltas = np.diff(points, axis=0, prepend=points[[0]])
    return np.linalg.norm(deltas, axis=1)


def _direction_change_degrees(points: np.ndarray) -> np.ndarray:
    lengths = np.linalg.norm(points, axis=1, keepdims=True)
    dirs = points / np.maximum(1e-6, lengths)
    angles = [0.0]
    for i in range(1, len(dirs)):
        dot = float(np.clip(np.dot(dirs[i - 1], dirs[i]), -1.0, 1.0))
        angles.append(math.degrees(math.acos(dot)))
    return np.asarray(angles, dtype=np.float32)


def _support_foot(left_support: np.ndarray, right_support: np.ndarray, frame: int) -> Tuple[Optional[str], float]:
    lo = max(0, frame - 2)
    hi = min(len(left_support), frame + 3)
    l = float(np.mean(left_support[lo:hi]))
    r = float(np.mean(right_support[lo:hi]))
    margin = abs(l - r)
    if margin < 8.0:
        return None, _clip01(margin / 8.0)
    return ("L", _clip01((r - l) / 40.0)) if l < r else ("R", _clip01((l - r) / 40.0))


def _phase_from_geometry(markers: Dict[str, np.ndarray], plane: Dict[str, Any]) -> Dict[str, Any]:
    origin = plane["origin"]
    normal = plane["normal"]

    toe_l_xyz = _get_marker(markers, TOE_ALIASES["L"])
    toe_r_xyz = _get_marker(markers, TOE_ALIASES["R"])
    heel_l_xyz = _get_marker(markers, HEEL_ALIASES["L"])
    heel_r_xyz = _get_marker(markers, HEEL_ALIASES["R"])
    ankle_l_xyz = _get_marker(markers, ANKLE_ALIASES["L"])
    ankle_r_xyz = _get_marker(markers, ANKLE_ALIASES["R"])
    toe_l = _signed_plane_distance(toe_l_xyz, origin, normal)
    toe_r = _signed_plane_distance(toe_r_xyz, origin, normal)
    heel_l = _signed_plane_distance(heel_l_xyz, origin, normal)
    heel_r = _signed_plane_distance(heel_r_xyz, origin, normal)
    ankle_l = _signed_plane_distance(ankle_l_xyz, origin, normal)
    ankle_r = _signed_plane_distance(ankle_r_xyz, origin, normal)
    hip = _get_marker(markers, HIP_ALIASES)
    if hip is None:
        raise KeyError("Missing a central hip marker such as C_HIP or PELVIS.")
    head = _get_marker(markers, HEAD_ALIASES)
    shoulder_l = _get_marker(markers, SHOULDER_L_ALIASES)
    shoulder_r = _get_marker(markers, SHOULDER_R_ALIASES)
    torso_xyz = None
    if head is not None and shoulder_l is not None and shoulder_r is not None:
        frames = min(len(head), len(shoulder_l), len(shoulder_r), len(hip))
        torso_xyz = (head[:frames] + shoulder_l[:frames] + shoulder_r[:frames]) / 3.0

    hip_height = _signed_plane_distance(hip, origin, normal)
    support_l = np.minimum(toe_l, heel_l)
    support_r = np.minimum(toe_r, heel_r)
    base_l = float(np.percentile(support_l, 5))
    base_r = float(np.percentile(support_r, 5))

    airborne = (support_l > (base_l + 70.0)) & (support_r > (base_r + 70.0))
    peak = int(np.argmax(hip_height))
    if not airborne[peak]:
        airborne = (support_l > (base_l + 55.0)) & (support_r > (base_r + 55.0))
    if not airborne[peak]:
        rel_hip = hip_height - float(np.percentile(hip_height, 10))
        airborne = rel_hip > max(40.0, 0.45 * float(np.max(rel_hip)))

    takeoff = peak
    while takeoff > 0 and airborne[takeoff - 1]:
        takeoff -= 1
    landing = peak
    while landing + 1 < len(airborne) and airborne[landing + 1]:
        landing += 1

    takeoff = max(1, takeoff)
    landing = min(len(airborne) - 2, landing)
    takeoff_foot, takeoff_conf = _support_foot(support_l, support_r, takeoff - 1)

    return {
        "frames": int(len(hip_height)),
        "takeoff_frame": int(takeoff),
        "landing_frame": int(landing),
        "peak_frame": int(peak),
        "takeoff_foot": takeoff_foot,
        "takeoff_foot_confidence": float(takeoff_conf),
        "base_l": base_l,
        "base_r": base_r,
        "normal": normal,
        "hip_xyz": hip,
        "torso_xyz": torso_xyz,
        "toe_l_xyz": toe_l_xyz,
        "toe_r_xyz": toe_r_xyz,
        "heel_l_xyz": heel_l_xyz,
        "heel_r_xyz": heel_r_xyz,
        "toe_l": toe_l,
        "toe_r": toe_r,
        "heel_l": heel_l,
        "heel_r": heel_r,
        "ankle_l": ankle_l,
        "ankle_r": ankle_r,
        "support_l": support_l,
        "support_r": support_r,
        "hip_height": hip_height,
    }


def _toe_pick_candidates(phase: Dict[str, Any], args: argparse.Namespace) -> List[Dict[str, Any]]:
    t = int(phase["takeoff_frame"])
    lo = max(0, t - int(args.window_pre))
    hi = min(int(phase["frames"]) - 1, t)
    rows: List[Dict[str, Any]] = []
    hip_xy = _project_to_plane(phase["hip_xyz"], phase["normal"])
    hip_speed = _horizontal_speed(hip_xy)
    torso_xy = None if phase["torso_xyz"] is None else _project_to_plane(phase["torso_xyz"], phase["normal"])

    for side in ("L", "R"):
        other = "R" if side == "L" else "L"
        toe_xyz = _project_to_plane(phase[f"toe_{side.lower()}_xyz"], phase["normal"])
        heel_xyz = _project_to_plane(phase[f"heel_{side.lower()}_xyz"], phase["normal"])
        toe = phase[f"toe_{side.lower()}"]
        heel = phase[f"heel_{side.lower()}"]
        ankle = phase[f"ankle_{side.lower()}"]
        support = phase[f"support_{side.lower()}"]
        other_support = phase[f"support_{other.lower()}"]
        base = float(phase[f"base_{side.lower()}"])
        expected_takeoff = phase["takeoff_foot"]
        toe_speed = _horizontal_speed(toe_xyz)
        heel_speed = _horizontal_speed(heel_xyz)
        foot_axis_turn = _direction_change_degrees(heel_xyz - toe_xyz)

        for frame in range(lo, hi + 1):
            toe_gap = float(toe[frame] - base)
            heel_gap = float(heel[frame] - toe[frame])
            ankle_gap = float(ankle[frame] - toe[frame])
            opp_post = min(len(other_support) - 1, frame + int(args.window_post))
            unload_delta = float(other_support[opp_post] - other_support[frame])
            toe_vel = 0.0 if frame == 0 else float(toe[frame] - toe[frame - 1])
            other_vel = 0.0 if frame == 0 else float(other_support[frame] - other_support[frame - 1])

            contact_strong = _clip01((args.contact_mm - toe_gap) / max(1.0, args.contact_mm))
            contact_soft = _clip01((args.contact_mm_soft - toe_gap) / max(1.0, args.contact_mm_soft))
            heel_lift = _clip01((heel_gap - args.heel_lift_mm_soft) / max(1.0, args.heel_lift_mm - args.heel_lift_mm_soft))
            ankle_extension = _clip01((ankle_gap - 55.0) / 60.0)
            unload_score = _clip01(unload_delta / max(1.0, args.other_unload_mm))
            timing_score = _clip01(1.0 - abs(t - frame) / max(1.0, float(args.window_pre)))
            assist_side_bonus = 0.15 if expected_takeoff is not None and side != expected_takeoff else 0.0
            toe_drop_bonus = _clip01((-toe_vel) / 20.0)
            other_rise_bonus = _clip01(other_vel / 20.0)
            toe_contact_gate = 1.0 if toe_gap <= float(args.max_candidate_toe_gap_mm) else 0.0
            pre_contact = 0
            idx = frame
            while idx >= lo and float(toe[idx] - base) <= float(args.max_candidate_toe_gap_mm):
                pre_contact += 1
                idx -= 1
            post_contact = 0
            idx = frame + 1
            while idx <= hi and float(toe[idx] - base) <= float(args.max_candidate_toe_gap_mm):
                post_contact += 1
                idx += 1
            contact_duration_score = _clip01((pre_contact - 1.0) / 4.0)
            pre_lo = max(lo, frame - 2)
            pre_hi = frame + 1
            post_lo = frame + 1
            post_hi = min(int(phase["frames"]), frame + 4)
            toe_pre_speed = float(np.mean(toe_speed[pre_lo:pre_hi]))
            toe_post_speed = float(np.mean(toe_speed[post_lo:post_hi])) if post_lo < post_hi else toe_pre_speed
            heel_pre_speed = float(np.mean(heel_speed[pre_lo:pre_hi]))
            heel_post_speed = float(np.mean(heel_speed[post_lo:post_hi])) if post_lo < post_hi else heel_pre_speed
            foot_axis_turn_pre_deg = float(np.mean(foot_axis_turn[pre_lo:pre_hi]))
            foot_axis_turn_post_deg = float(np.mean(foot_axis_turn[post_lo:post_hi])) if post_lo < post_hi else foot_axis_turn_pre_deg
            hip_pre_speed = float(np.mean(hip_speed[pre_lo:pre_hi]))
            hip_post_speed = float(np.mean(hip_speed[post_lo:post_hi])) if post_lo < post_hi else hip_pre_speed
            center = hip_xy[min(frame, len(hip_xy) - 1)]
            vel = hip_xy[min(len(hip_xy) - 1, frame + 1)] - hip_xy[max(0, frame - 1)]
            vel_norm = float(np.linalg.norm(vel))
            forward = vel / vel_norm if vel_norm > 1e-6 else np.asarray([1.0, 0.0, 0.0], dtype=np.float32)
            candidate_forward_offset = float(np.dot(toe_xyz[min(frame, len(toe_xyz) - 1)] - center, forward))
            torso_ahead_of_pick_mm = 0.0
            if torso_xy is not None:
                torso_ahead_of_pick_mm = float(
                    np.dot(
                        torso_xy[min(frame, len(torso_xy) - 1)] - toe_xyz[min(frame, len(toe_xyz) - 1)],
                        forward,
                    )
                )
            other_ankle_lift_mm = float(phase[f"ankle_{other.lower()}"][frame] - phase[f"ankle_{side.lower()}"][frame])
            other_toe_lift_mm = float(phase[f"toe_{other.lower()}"][frame] - toe[frame])
            lag_ratio = hip_pre_speed / max(1.0, toe_pre_speed)
            toe_lag_score = _clip01((lag_ratio - 1.15) / 1.1)
            release_gain = toe_post_speed - toe_pre_speed
            release_score = _clip01((release_gain - 8.0) / 22.0)
            jerk_score = _clip01(abs(float(np.mean(np.diff(toe_speed[max(lo, frame - 2):min(int(phase["frames"]), frame + 3)])))) / 12.0)
            co_motion_ratio = abs(toe_pre_speed - hip_pre_speed) / max(1.0, hip_pre_speed)
            co_motion_penalty = _clip01((0.42 - co_motion_ratio) / 0.42)
            heel_toe_speed_ratio = heel_pre_speed / max(1.0, toe_pre_speed)
            foot_axis_pivot_score = _clip01((heel_toe_speed_ratio - 1.15) / 1.2) * _clip01((foot_axis_turn_pre_deg - 5.0) / 10.0)
            blade_unit_motion_penalty = _clip01((1.1 - heel_toe_speed_ratio) / 0.35) * _clip01((12.0 - foot_axis_turn_pre_deg) / 12.0)
            candidate_behind_body_penalty = _clip01((-candidate_forward_offset - 20.0) / 120.0)
            torso_ahead_penalty = _clip01((torso_ahead_of_pick_mm - 20.0) / 180.0)
            free_leg_overswing_penalty = max(
                _clip01((other_ankle_lift_mm - 180.0) / 140.0),
                0.7 * _clip01((other_toe_lift_mm - 180.0) / 140.0),
            )
            lingering_contact_penalty = _clip01((post_contact - 2.0) / 2.0) * _clip01((0.45 - release_score) / 0.45)
            no_release_penalty = _clip01((toe_pre_speed - toe_post_speed) / 18.0) * _clip01((0.35 - release_score) / 0.35)
            is_assist_side = expected_takeoff is not None and side != expected_takeoff
            assist_pattern_score = (
                0.45 * contact_duration_score
                + 0.30 * toe_lag_score
                + 0.25 * release_score
            )
            opposite_assist_bonus = 0.16 * assist_pattern_score if is_assist_side else 0.0
            same_foot_push_penalty = 0.0
            if expected_takeoff is not None and side == expected_takeoff:
                same_foot_push_penalty = 0.18 * (
                    0.45 * unload_score
                    + 0.30 * max(0.0, 1.0 - toe_lag_score)
                    + 0.25 * max(0.0, 1.0 - release_score)
                )

            score = (
                0.20 * max(contact_strong, 0.7 * contact_soft)
                + 0.15 * heel_lift
                + 0.11 * unload_score
                + 0.06 * ankle_extension
                + 0.05 * timing_score
                + 0.04 * toe_drop_bonus
                + 0.04 * other_rise_bonus
                + 0.14 * contact_duration_score
                + 0.16 * toe_lag_score
                + 0.13 * release_score
                + 0.05 * jerk_score
                + assist_side_bonus
                + opposite_assist_bonus
            )
            score *= toe_contact_gate
            flat_support_penalty = _clip01((20.0 - heel_gap) / 20.0) * _clip01((args.contact_mm_soft - toe_gap) / max(1.0, args.contact_mm_soft))
            score -= 0.18 * flat_support_penalty
            score -= 0.22 * co_motion_penalty
            score -= same_foot_push_penalty
            score -= 0.10 * blade_unit_motion_penalty
            score -= 0.22 * candidate_behind_body_penalty
            score -= 0.16 * torso_ahead_penalty
            score -= 0.20 * free_leg_overswing_penalty
            score -= 0.24 * lingering_contact_penalty
            score -= 0.18 * no_release_penalty
            if post_contact > 2:
                score -= 0.10 * _clip01((post_contact - 2.0) / 3.0)
            rows.append(
                {
                    "side": side,
                    "frame": frame,
                    "score": float(_clip01(score)),
                    "toe_gap_mm": toe_gap,
                    "heel_minus_toe_mm": heel_gap,
                    "ankle_minus_toe_mm": ankle_gap,
                    "other_support_rise_mm": unload_delta,
                    "toe_vertical_velocity_mm_per_frame": toe_vel,
                    "other_support_velocity_mm_per_frame": other_vel,
                    "timing_to_takeoff": int(t - frame),
                    "assist_side_bonus": assist_side_bonus,
                    "toe_contact_gate": toe_contact_gate,
                    "contact_duration_frames": pre_contact,
                    "post_contact_frames": post_contact,
                    "toe_pre_speed_mm_per_frame": toe_pre_speed,
                    "toe_post_speed_mm_per_frame": toe_post_speed,
                    "heel_pre_speed_mm_per_frame": heel_pre_speed,
                    "heel_post_speed_mm_per_frame": heel_post_speed,
                    "hip_pre_speed_mm_per_frame": hip_pre_speed,
                    "hip_post_speed_mm_per_frame": hip_post_speed,
                    "foot_axis_turn_pre_deg": foot_axis_turn_pre_deg,
                    "foot_axis_turn_post_deg": foot_axis_turn_post_deg,
                    "toe_lag_score": toe_lag_score,
                    "release_score": release_score,
                    "jerk_score": jerk_score,
                    "co_motion_penalty": co_motion_penalty,
                    "heel_toe_speed_ratio": heel_toe_speed_ratio,
                    "foot_axis_pivot_score": foot_axis_pivot_score,
                    "blade_unit_motion_penalty": blade_unit_motion_penalty,
                    "is_assist_side": float(1.0 if is_assist_side else 0.0),
                    "assist_pattern_score": assist_pattern_score,
                    "opposite_assist_bonus": opposite_assist_bonus,
                    "same_foot_push_penalty": same_foot_push_penalty,
                    "candidate_forward_offset_mm": candidate_forward_offset,
                    "torso_ahead_of_pick_mm": torso_ahead_of_pick_mm,
                    "other_ankle_lift_mm": other_ankle_lift_mm,
                    "other_toe_lift_mm": other_toe_lift_mm,
                    "candidate_behind_body_penalty": candidate_behind_body_penalty,
                    "torso_ahead_penalty": torso_ahead_penalty,
                    "free_leg_overswing_penalty": free_leg_overswing_penalty,
                    "lingering_contact_penalty": lingering_contact_penalty,
                    "no_release_penalty": no_release_penalty,
                }
            )
    rows.sort(key=lambda x: x["score"], reverse=True)
    return rows


def _classify(best: Dict[str, Any], phase: Dict[str, Any], args: argparse.Namespace) -> Dict[str, Any]:
    conf = float(best["score"])
    if conf >= float(args.yes_threshold):
        value: Optional[bool] = True
    elif conf <= float(args.no_threshold):
        value = False
    else:
        value = None
    return {
        "value": value,
        "confidence": conf,
        "toe_pick_foot": best["side"],
        "toe_pick_frame": int(best["frame"]),
        "takeoff_frame": int(phase["takeoff_frame"]),
        "landing_frame": int(phase["landing_frame"]),
        "takeoff_foot": phase["takeoff_foot"],
        "takeoff_foot_confidence": phase["takeoff_foot_confidence"],
        "best_features": {
            "toe_gap_mm": float(best["toe_gap_mm"]),
            "heel_minus_toe_mm": float(best["heel_minus_toe_mm"]),
            "ankle_minus_toe_mm": float(best["ankle_minus_toe_mm"]),
            "other_support_rise_mm": float(best["other_support_rise_mm"]),
            "timing_to_takeoff": int(best["timing_to_takeoff"]),
            "contact_duration_frames": int(best["contact_duration_frames"]),
            "post_contact_frames": int(best["post_contact_frames"]),
            "toe_pre_speed_mm_per_frame": float(best["toe_pre_speed_mm_per_frame"]),
            "toe_post_speed_mm_per_frame": float(best["toe_post_speed_mm_per_frame"]),
            "heel_pre_speed_mm_per_frame": float(best["heel_pre_speed_mm_per_frame"]),
            "heel_post_speed_mm_per_frame": float(best["heel_post_speed_mm_per_frame"]),
            "hip_pre_speed_mm_per_frame": float(best["hip_pre_speed_mm_per_frame"]),
            "foot_axis_turn_pre_deg": float(best["foot_axis_turn_pre_deg"]),
            "foot_axis_turn_post_deg": float(best["foot_axis_turn_post_deg"]),
            "toe_lag_score": float(best["toe_lag_score"]),
            "release_score": float(best["release_score"]),
            "jerk_score": float(best["jerk_score"]),
            "co_motion_penalty": float(best["co_motion_penalty"]),
            "heel_toe_speed_ratio": float(best["heel_toe_speed_ratio"]),
            "foot_axis_pivot_score": float(best["foot_axis_pivot_score"]),
            "blade_unit_motion_penalty": float(best["blade_unit_motion_penalty"]),
            "is_assist_side": bool(best["is_assist_side"]),
            "assist_pattern_score": float(best["assist_pattern_score"]),
            "opposite_assist_bonus": float(best["opposite_assist_bonus"]),
            "same_foot_push_penalty": float(best["same_foot_push_penalty"]),
            "candidate_forward_offset_mm": float(best["candidate_forward_offset_mm"]),
            "torso_ahead_of_pick_mm": float(best["torso_ahead_of_pick_mm"]),
            "other_ankle_lift_mm": float(best["other_ankle_lift_mm"]),
            "other_toe_lift_mm": float(best["other_toe_lift_mm"]),
            "candidate_behind_body_penalty": float(best["candidate_behind_body_penalty"]),
            "torso_ahead_penalty": float(best["torso_ahead_penalty"]),
            "free_leg_overswing_penalty": float(best["free_leg_overswing_penalty"]),
            "lingering_contact_penalty": float(best["lingering_contact_penalty"]),
            "no_release_penalty": float(best["no_release_penalty"]),
        },
    }


def _save_visualization(
    out_path: Path,
    markers: Dict[str, np.ndarray],
    plane: Dict[str, Any],
    result: Dict[str, Any],
    phase: Dict[str, Any],
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    frame = int(result["toe_pick_frame"])
    takeoff = int(phase["takeoff_frame"])
    foot = str(result["toe_pick_foot"])
    other = "R" if foot == "L" else "L"
    toe = _get_marker(markers, TOE_ALIASES[foot])
    heel = _get_marker(markers, HEEL_ALIASES[foot])
    ankle = _get_marker(markers, ANKLE_ALIASES[foot])
    other_toe = _get_marker(markers, TOE_ALIASES[other])
    other_heel = _get_marker(markers, HEEL_ALIASES[other])
    if any(arr is None for arr in (toe, heel, ankle, other_toe, other_heel)):
        return

    xmin = float(min(toe[frame, 0], heel[frame, 0], other_toe[frame, 0], other_heel[frame, 0])) - 300.0
    xmax = float(max(toe[frame, 0], heel[frame, 0], other_toe[frame, 0], other_heel[frame, 0])) + 300.0
    ymin = float(min(toe[frame, 1], heel[frame, 1], other_toe[frame, 1], other_heel[frame, 1])) - 300.0
    ymax = float(max(toe[frame, 1], heel[frame, 1], other_toe[frame, 1], other_heel[frame, 1])) + 300.0

    grid_x = np.asarray([[xmin, xmax], [xmin, xmax]], dtype=np.float32)
    grid_y = np.asarray([[ymin, ymin], [ymax, ymax]], dtype=np.float32)
    if bool(plane.get("z0_assumption", False)):
        grid_z = np.zeros_like(grid_x)
    else:
        origin = plane["origin"]
        normal = plane["normal"]
        d = -float(np.dot(origin, normal))
        grid_z = -(normal[0] * grid_x + normal[1] * grid_y + d) / max(1e-6, normal[2])

    fig = plt.figure(figsize=(12, 4))
    views = [(15, -90, "Side"), (15, 0, "Front"), (65, -45, "Oblique")]
    for idx, (elev, azim, title) in enumerate(views, start=1):
        ax = fig.add_subplot(1, 3, idx, projection="3d")
        ax.plot_surface(grid_x, grid_y, grid_z, alpha=0.16, color="#8fd3ff")
        ax.scatter(*toe[frame], c="tab:red", s=55, label=f"{foot} toe")
        ax.scatter(*heel[frame], c="tab:orange", s=55, label=f"{foot} heel")
        ax.scatter(*ankle[frame], c="tab:brown", s=45, label=f"{foot} ankle")
        ax.scatter(*other_toe[frame], c="tab:blue", s=50, label=f"{other} toe")
        ax.scatter(*other_heel[frame], c="tab:cyan", s=50, label=f"{other} heel")
        trace_lo = max(0, frame - 6)
        trace_hi = min(len(toe), frame + 1)
        ax.plot(toe[trace_lo:trace_hi, 0], toe[trace_lo:trace_hi, 1], toe[trace_lo:trace_hi, 2], c="tab:red", lw=2)
        ax.plot(other_toe[trace_lo:trace_hi, 0], other_toe[trace_lo:trace_hi, 1], other_toe[trace_lo:trace_hi, 2], c="tab:blue", lw=2)
        ax.set_title(f"{title}\nframe={frame} takeoff={takeoff}")
        ax.view_init(elev=elev, azim=azim)
        ax.set_xlabel("X")
        ax.set_ylabel("Y")
        ax.set_zlabel("Z")
    fig.suptitle(
        f"Toe-pick={result['value']} conf={result['confidence']:.3f} foot={foot} "
        f"frame={frame} takeoff={takeoff}",
        fontsize=11,
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _run_one(path: Path, args: argparse.Namespace) -> Dict[str, Any]:
    loaded = _load_markers(path, qtm_parts_mode=getattr(args, "qtm_parts_mode", "merge"))
    markers = loaded["markers"]
    plane = _infer_ground_frame(markers)
    phase = _phase_from_geometry(markers, plane)
    candidates = _toe_pick_candidates(phase, args)
    best = candidates[0]
    result = _classify(best, phase, args)
    payload = {
        "input_path": str(path.resolve()),
        "source_type": loaded["source_type"],
        "fps": float(loaded["fps"]),
        "ground_plane": {
            "source": plane["source"],
            "origin": [float(x) for x in plane["origin"]],
            "normal": [float(x) for x in plane["normal"]],
            "z0_assumption": bool(plane["z0_assumption"]),
        },
        "decision": result,
        "top_candidates": candidates[:5],
        "phase_summary": {
            "takeoff_frame": int(phase["takeoff_frame"]),
            "landing_frame": int(phase["landing_frame"]),
            "peak_frame": int(phase["peak_frame"]),
            "takeoff_foot": phase["takeoff_foot"],
            "takeoff_foot_confidence": float(phase["takeoff_foot_confidence"]),
            "base_l_mm": float(phase["base_l"]),
            "base_r_mm": float(phase["base_r"]),
        },
        "notes": [
            "Detection is based on 3D geometry, not camera viewpoint.",
            "Multiple 3D angles are only used for visualization/debugging because the mocap coordinates are already view-invariant.",
            "FS-Jump3D ground is assumed normalized to z=0 when lab markers are present or missing.",
        ],
    }
    return payload


def main() -> None:
    args = parse_args()
    files = list(_iter_input_files(args.inputs))
    if not files:
        raise SystemExit("No .c3d or .json inputs found.")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary: List[Dict[str, Any]] = []
    for path in files:
        try:
            payload = _run_one(path, args)
            out_json = args.out_dir / f"{_stable_name(path)}_toe_pick.json"
            out_json.write_text(json.dumps(payload, indent=2))
            if args.viz:
                loaded = _load_markers(path)
                phase = _phase_from_geometry(loaded["markers"], _infer_ground_frame(loaded["markers"]))
                out_png = args.out_dir / f"{_stable_name(path)}_toe_pick_angles.png"
                _save_visualization(out_png, loaded["markers"], _infer_ground_frame(loaded["markers"]), payload["decision"], phase)
            summary.append(
                {
                    "input": str(path),
                    "toe_pick": payload["decision"]["value"],
                    "confidence": payload["decision"]["confidence"],
                    "foot": payload["decision"]["toe_pick_foot"],
                    "frame": payload["decision"]["toe_pick_frame"],
                    "takeoff_frame": payload["decision"]["takeoff_frame"],
                }
            )
            print(
                f"{path.name}: toe_pick={payload['decision']['value']} "
                f"conf={payload['decision']['confidence']:.3f} "
                f"foot={payload['decision']['toe_pick_foot']} "
                f"frame={payload['decision']['toe_pick_frame']} "
                f"takeoff={payload['decision']['takeoff_frame']}"
            )
        except Exception as exc:
            summary.append({"input": str(path), "error": str(exc)})
            print(f"{path.name}: ERROR {exc}")

    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
