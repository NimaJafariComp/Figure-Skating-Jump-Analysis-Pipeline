#!/usr/bin/env python3
"""Render FS-Jump3D JSON/C3D frames with the official FS-Jump3D pose rig.

Adapted from the official FS-Jump3D developers' ``utils/visualization.ipynb``
and ``utils/rig.json``: https://github.com/ryota-skating/FS-Jump3D

The original FSJUMP3D_CONNECTIONS and ORIGINAL 84-keypoint rig are preserved.
This repository-specific adapter only adds input loading and file output.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import plotly.graph_objects as go


REPO_ROOT = Path(__file__).resolve().parents[1]


# Original FS-Jump3D developers' connectivity, copied without modification.
FSJUMP3D_CONNECTIONS: list[tuple[int, int]] = [
    (0, 3), (0, 45), (1, 4), (1, 22), (2, 5), (2, 23), (3, 6), (3, 24),
    (4, 6), (4, 7), (4, 8), (4, 83), (5, 6), (5, 7), (5, 83), (6, 8),
    (7, 8), (8, 9), (9, 10), (9, 11), (9, 14), (10, 12), (11, 13),
    (12, 13), (14, 15), (15, 16), (15, 17), (15, 18), (15, 19),
    (16, 20), (17, 21), (22, 23), (22, 24), (22, 25), (23, 24),
    (23, 25), (24, 26), (25, 26), (26, 27), (27, 28), (27, 29),
    (27, 32), (28, 30), (29, 31), (30, 31), (32, 33), (33, 34),
    (33, 35), (33, 36), (33, 37), (34, 38), (35, 39), (40, 42),
    (40, 43), (41, 42), (41, 43), (44, 55), (44, 70), (45, 47),
    (45, 54), (45, 69), (46, 56), (46, 71), (47, 52), (48, 50),
    (48, 51), (49, 50), (49, 51), (53, 55), (53, 56), (53, 57),
    (53, 58), (54, 55), (54, 56), (56, 71), (58, 60), (58, 61),
    (58, 62), (59, 60), (59, 61), (62, 63), (62, 64), (62, 65),
    (63, 66), (64, 67), (68, 70), (68, 71), (68, 72), (69, 70),
    (69, 71), (72, 73), (73, 75), (73, 76), (73, 77), (74, 75),
    (74, 76), (77, 78), (77, 79), (77, 80), (78, 81), (79, 82),
]

# Original ``ORIGINAL`` rig from FS-Jump3D developers' utils/rig.json.
ORIGINAL_RIG: tuple[tuple[str, ...], ...] = (
    ("PELVIS",), ("C_ASIS",), ("SACR",), ("C_HIP",), ("RASI",), ("RPSI",),
    ("RHIP",), ("RTRO",), ("RTHI",), ("RKNE",), ("RKNM",), ("RKNL",),
    ("R_Medial Tibial Condyle",), ("R_Lateral Tibial Condyle",), ("RTIB",),
    ("RANK",), ("RANM",), ("RANL",), ("RHEL",), ("R_Toe",), ("RBAM",),
    ("RMT5",), ("LASI",), ("LPSI",), ("LHIP",), ("LTRO",), ("LTHI",),
    ("LKNE",), ("LKNM",), ("LKNL",), ("L_Medial Tibial Condyle",),
    ("L_Lateral Tibial Condyle",), ("LTIB",), ("LANK",), ("LANM",), ("LANL",),
    ("LHEL",), ("L_Toe",), ("LBAM",), ("LMT5",), ("Xiphoid",), ("T10",),
    ("RRIB",), ("LRIB",), ("Manubrium",), ("CLAV",), ("C7",), ("EARC",),
    ("Nasion",), ("BHED",), ("REAR",), ("LEAR",), ("Vertex",),
    ("L_Shoulder Joint",), ("LSHO",), ("LSHF",), ("LSHB",), ("LUPA",),
    ("LELB",), ("LFRA",), ("LELL",), ("LELM",), ("LWRT",), ("LWSL",),
    ("LWSM",), ("LHND",), ("LMP2",), ("LMP5",), ("R_Shoulder Joint",),
    ("RSHO",), ("RSHF",), ("RSHB",), ("RUPA",), ("RELB",), ("RFRA",),
    ("RELL",), ("RELM",), ("RWRT",), ("RWSL",), ("RWSM",), ("RHND",),
    ("RMP2",), ("RMP5",), ("RHIP_Z",),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="One FS-Jump3D .json or .c3d clip.")
    parser.add_argument("--frames", default="1", help="Comma-separated, one-based source frame numbers.")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "figures" / "jump_frames")
    parser.add_argument("--output-prefix", help="Output stem; defaults to the input clip name.")
    parser.add_argument("--output-start-index", type=int, default=1, help="One-based index for the first output file.")
    parser.add_argument("--camera-frames", help="Two one-based source frames that define one locked camera direction.")
    parser.add_argument("--format", choices=("html", "png"), default="html", help="HTML is interactive; PNG requires kaleido.")
    parser.add_argument("--hide-labels", action="store_true", help="Hide the official keypoint index labels.")
    return parser.parse_args()


def _main_part(marker: Mapping[str, object]) -> Mapping[str, object]:
    parts = marker.get("Parts") or []
    if not parts:
        raise ValueError(f"Marker {marker.get('Name')!r} has no trajectory parts.")
    return max(parts, key=lambda part: int(part["Range"]["End"]) - int(part["Range"]["Start"]))


def _load_qtm_pose_sequence(path: Path) -> tuple[np.ndarray, int]:
    """Follow the provider's format.py: use one shared range across all markers."""
    marker_data = json.loads(path.read_text()).get("Markers") or []
    markers = {str(marker.get("Name")): marker for marker in marker_data}
    missing = [name for aliases in ORIGINAL_RIG for name in aliases if name not in markers]
    if missing:
        raise ValueError(f"Missing markers required by the official ORIGINAL rig: {', '.join(missing)}")
    parts = {name: _main_part(markers[name]) for aliases in ORIGINAL_RIG for name in aliases}
    first_source_frame = max(int(part["Range"]["Start"]) for part in parts.values())
    last_source_frame = min(int(part["Range"]["End"]) for part in parts.values())
    if first_source_frame > last_source_frame:
        raise ValueError("The official rig markers have no shared time range.")

    trajectories: dict[str, np.ndarray] = {}
    for name, part in parts.items():
        part_start = int(part["Range"]["Start"])
        offset = first_source_frame - part_start
        length = last_source_frame - first_source_frame + 1
        values = np.asarray(part["Values"], dtype=np.float32)
        trajectories[name] = values[offset:offset + length, :3]
    return _format_pose_sequence(trajectories), first_source_frame


def _load_c3d_pose_sequence(path: Path) -> tuple[np.ndarray, int]:
    try:
        import ezc3d  # type: ignore
    except ModuleNotFoundError as exc:
        raise RuntimeError("C3D rendering requires ezc3d. Use the JSON version of the clip instead.") from exc
    c3d = ezc3d.c3d(str(path))
    labels = [str(label).strip() for label in c3d["parameters"]["POINT"]["LABELS"]["value"]]
    points = np.asarray(c3d["data"]["points"], dtype=np.float32)
    trajectories = {label: points[:3, index, :].T for index, label in enumerate(labels)}
    return _format_pose_sequence(trajectories), 1


def _format_pose_sequence(trajectories: Mapping[str, np.ndarray]) -> np.ndarray:
    """Apply the provider's ORIGINAL rig while preserving frame alignment."""
    total_frames = min(len(trajectories[name]) for aliases in ORIGINAL_RIG for name in aliases)
    pose = np.full((total_frames, len(ORIGINAL_RIG), 3), np.nan, dtype=np.float32)
    for index, aliases in enumerate(ORIGINAL_RIG):
        available = [trajectories[name][:total_frames, :3] for name in aliases if name in trajectories]
        if len(available) != len(aliases):
            continue
        pose[:, index, :] = np.mean(np.stack(available, axis=1), axis=1)
    pose[np.all(pose == 0.0, axis=2)] = np.nan
    return pose


def _load_pose_sequence(path: Path) -> tuple[np.ndarray, int]:
    if path.suffix.lower() == ".json":
        return _load_qtm_pose_sequence(path)
    return _load_c3d_pose_sequence(path)


def _side_view_camera(pose_sequence: np.ndarray, first_frame: int, last_frame: int) -> dict[str, dict[str, float]]:
    """Lock one camera perpendicular to the selected sequence's travel direction."""
    velocity = pose_sequence[last_frame, 0, :2] - pose_sequence[first_frame, 0, :2]
    if not np.all(np.isfinite(velocity)) or float(np.linalg.norm(velocity)) < 1e-6:
        velocity = np.asarray([1.0, 0.0], dtype=np.float32)
    direction = velocity / np.linalg.norm(velocity)
    lateral = np.asarray([-direction[1], direction[0]])
    return {
        "up": {"x": 0.0, "y": 0.0, "z": 1.0},
        "center": {"x": 0.0, "y": 0.0, "z": 0.0},
        "eye": {"x": float(2.5 * lateral[0]), "y": float(2.5 * lateral[1]), "z": 0.15},
    }


def show_3d_pose_plotly(pose3d: np.ndarray, show_labels: bool, camera: dict[str, dict[str, float]]) -> go.Figure:
    """Provider visualizer with a fixed lateral camera for reproducible figures."""
    valid = np.all(np.isfinite(pose3d), axis=1)
    if not np.any(valid):
        raise ValueError("No official FS-Jump3D rig points are available for this frame.")
    visible = pose3d[valid]
    text = [str(index) for index in np.flatnonzero(valid)] if show_labels else None
    scatter_points = go.Scatter3d(
        x=visible[:, 0], y=visible[:, 1], z=visible[:, 2],
        mode="markers+text" if show_labels else "markers",
        marker=dict(size=1.5, color="black"), text=text, textposition="top center", showlegend=False,
    )
    lines: list[go.Scatter3d] = []
    for first, second in FSJUMP3D_CONNECTIONS:
        if not (valid[first] and valid[second]):
            continue
        points = pose3d[[first, second]]
        lines.append(go.Scatter3d(
            x=points[:, 0], y=points[:, 1], z=points[:, 2], mode="lines",
            line=dict(width=4, color="red"), showlegend=False,
        ))
    center = visible[0]
    figure = go.Figure(data=[scatter_points, *lines])
    figure.update_layout(
        scene=dict(
            xaxis=dict(title="X", range=[center[0] - 1000, center[0] + 1000]),
            yaxis=dict(title="Y", range=[center[1] - 1000, center[1] + 1000]),
            zaxis=dict(title="Z", range=[center[2] - 1000, center[2] + 1000]),
            xaxis_visible=False, yaxis_visible=False, zaxis_visible=False, camera=camera,
        ),
        scene_aspectmode="cube", margin=dict(r=10, l=10, b=10, t=10), width=800, height=800,
    )
    return figure


def _requested_frames(raw_frames: str, first_source_frame: int, total_frames: int) -> Sequence[int]:
    frames: list[int] = []
    for raw in raw_frames.split(","):
        try:
            one_based = int(raw.strip())
        except ValueError as exc:
            raise SystemExit(f"Invalid frame {raw!r}; use comma-separated integers.") from exc
        source_end = first_source_frame + total_frames - 1
        if not first_source_frame <= one_based <= source_end:
            raise SystemExit(f"Frame {one_based} is outside the available range {first_source_frame}..{source_end}.")
        frames.append(one_based - first_source_frame)
    return frames


def main() -> None:
    args = parse_args()
    if not args.input.is_file() or args.input.suffix.lower() not in {".json", ".c3d"}:
        raise SystemExit("Input must be an existing FS-Jump3D .json or .c3d clip.")
    pose_sequence, first_source_frame = _load_pose_sequence(args.input)
    total_frames = len(pose_sequence)
    prefix = args.output_prefix or args.input.stem
    args.out_dir.mkdir(parents=True, exist_ok=True)
    frames = _requested_frames(args.frames, first_source_frame, total_frames)
    camera_frames = _requested_frames(args.camera_frames, first_source_frame, total_frames) if args.camera_frames else frames
    if len(camera_frames) != 2:
        raise SystemExit("--camera-frames must contain exactly two source frame numbers.")
    camera = _side_view_camera(pose_sequence, camera_frames[0], camera_frames[1])
    if args.output_start_index < 1:
        raise SystemExit("--output-start-index must be at least 1.")
    for output_index, frame in enumerate(frames, start=args.output_start_index):
        figure = show_3d_pose_plotly(pose_sequence[frame], not args.hide_labels, camera)
        output_path = args.out_dir / f"{prefix}_{output_index:02d}.{args.format}"
        if args.format == "html":
            figure.write_html(output_path, include_plotlyjs=True)
        else:
            try:
                figure.write_image(output_path)
            except RuntimeError as exc:
                if "Google Chrome" in str(exc):
                    raise SystemExit(
                        "PNG export needs Google Chrome for Kaleido. Install Chrome, then rerun this command; "
                        "interactive HTML output does not require Chrome."
                    ) from exc
                raise
        print(f"source frame {frame + first_source_frame:>3} -> {output_path}")


if __name__ == "__main__":
    main()
