"""Trajectory recorder.

Writes one JSON object per line. Line 1 is a `type:"machine"` header with
the geometry the renderer needs; subsequent lines are `type:"frame"` records
with the per-step ball/flipper state. The Godot frontend reads these to
"watch the NN" without needing Python at runtime.

Inactive walls (those masked off in the padded array) are filtered out of the
header so the consumer never has to know about the masking convention.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .machine import PLAY_HEIGHT, PLAY_WIDTH
from .types import Machine, State


def serialize_machine(machine: Machine) -> dict:
    walls = np.asarray(machine.walls)
    wall_mask = np.asarray(machine.wall_mask)
    bumper_mask = np.asarray(machine.bumper_mask)
    bumpers = []
    if bumper_mask.any():
        bp = np.asarray(machine.bumper_pos)
        br = np.asarray(machine.bumper_radius)
        bs = np.asarray(machine.bumper_score)
        for i in range(len(bumper_mask)):
            if bumper_mask[i]:
                bumpers.append({
                    "pos": [float(bp[i, 0]), float(bp[i, 1])],
                    "radius": float(br[i]),
                    "score": float(bs[i]),
                })
    return {
        "type": "machine",
        "play_width": float(PLAY_WIDTH),
        "play_height": float(PLAY_HEIGHT),
        "ball_radius": float(machine.ball_radius),
        "drain_y": float(machine.drain_y),
        "walls": walls[wall_mask].tolist(),
        "bumpers": bumpers,
        "flipper_pivot": np.asarray(machine.flipper_pivot).tolist(),
        "flipper_length": np.asarray(machine.flipper_length).tolist(),
        "flipper_rest_angle": np.asarray(machine.flipper_rest_angle).tolist(),
        "flipper_active_angle": np.asarray(machine.flipper_active_angle).tolist(),
        "spawn_pos": np.asarray(machine.spawn_pos).tolist(),
    }


def serialize_frame(frame_idx: int, state: State, action) -> dict:
    return {
        "type": "frame",
        "frame": frame_idx,
        "ball_pos": [float(state.ball_pos[0]), float(state.ball_pos[1])],
        "flipper_angle": [float(state.flipper_angle[0]), float(state.flipper_angle[1])],
        "score": float(state.score),
        "done": bool(state.done),
        "action": [bool(action[0]), bool(action[1])],
    }


class TrajectoryWriter:
    """Streams one rollout to a `.jsonl` file. Use as a context manager."""

    def __init__(self, path: str | Path, machine: Machine):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._f = self.path.open("w", encoding="utf-8")
        self._f.write(json.dumps(serialize_machine(machine)) + "\n")
        self.frame = 0

    def append(self, state: State, action) -> None:
        self._f.write(json.dumps(serialize_frame(self.frame, state, action)) + "\n")
        self.frame += 1

    def close(self) -> None:
        if not self._f.closed:
            self._f.close()

    def __enter__(self) -> "TrajectoryWriter":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
