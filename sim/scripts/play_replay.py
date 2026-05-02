"""Render a JSONL trajectory to GIF/MP4 (or interactive matplotlib window).

Reads files written by `pinball_sim.recorder.TrajectoryWriter`. The first line
is a `type:"machine"` header with the geometry; subsequent lines are
`type:"frame"` records.

Usage:
    python scripts/play_replay.py path/to/rollout.jsonl
    python scripts/play_replay.py path/to/rollout.jsonl --save out.gif
"""

import argparse
import json

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation


def load_trajectory(path: str):
    with open(path, encoding="utf-8") as f:
        lines = [json.loads(line) for line in f]
    header = lines[0]
    if header.get("type") != "machine":
        raise ValueError(f"first line must be a 'machine' record, got {header.get('type')!r}")
    frames = [line for line in lines[1:] if line.get("type") == "frame"]
    return header, frames


def animate(header, frames, save_path=None):
    fig, ax = plt.subplots(figsize=(5, 8))
    ax.set_xlim(-0.5, header["play_width"] + 0.5)
    ax.set_ylim(-1.0, header["play_height"] + 0.5)
    ax.set_aspect("equal")
    ax.set_facecolor("#1a1a2e")

    for w in header["walls"]:
        ax.plot(
            [w[0][0], w[1][0]],
            [w[0][1], w[1][1]],
            color="white",
            linewidth=2,
        )
    for b in header.get("bumpers", []):
        ax.add_patch(mpatches.Circle(
            (b["pos"][0], b["pos"][1]),
            b["radius"], facecolor="#ffd60a", edgecolor="white", linewidth=1.0,
        ))
    ax.axhline(header["drain_y"], color="red", linestyle="--", alpha=0.5, linewidth=1)

    ball_radius = header["ball_radius"]
    ball_patch = mpatches.Circle((0, -10), ball_radius, facecolor="#4cc9f0", edgecolor="white")
    ax.add_patch(ball_patch)

    pivot = np.asarray(header["flipper_pivot"])
    length = np.asarray(header["flipper_length"])
    flipper_lines = [
        ax.plot([], [], color="#f72585", linewidth=5, solid_capstyle="round")[0]
        for _ in range(2)
    ]
    ax.plot(pivot[:, 0], pivot[:, 1], "o", color="#f72585")
    title = ax.set_title("")

    def update(i):
        f = frames[i]
        ball_patch.center = (f["ball_pos"][0], f["ball_pos"][1])
        angles = f["flipper_angle"]
        for k in range(2):
            tip_x = pivot[k, 0] + length[k] * np.cos(angles[k])
            tip_y = pivot[k, 1] + length[k] * np.sin(angles[k])
            flipper_lines[k].set_data([pivot[k, 0], tip_x], [pivot[k, 1], tip_y])
        action = f.get("action", [False, False])
        title.set_text(
            f"frame {f['frame']}/{len(frames) - 1}  "
            f"score {f['score']:+.2f}  "
            f"L {'#' if action[0] else '_'}  R {'#' if action[1] else '_'}  "
            f"{'DRAIN' if f['done'] else ''}"
        )
        return [ball_patch, *flipper_lines, title]

    anim = FuncAnimation(fig, update, frames=len(frames), interval=1000 / 60, blit=False, repeat=False)
    if save_path:
        if save_path.endswith(".gif"):
            anim.save(save_path, fps=60, writer="pillow")
        else:
            anim.save(save_path, fps=60)
        print(f"saved {save_path}")
    else:
        plt.show()
    return anim


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("path", help="path to .jsonl trajectory")
    parser.add_argument("--save", default=None, help="output animation path (.gif or .mp4)")
    args = parser.parse_args()

    header, frames = load_trajectory(args.path)
    print(f"{len(frames)} frames; {len(header['walls'])} walls; final score {frames[-1]['score']:.2f}; drained={frames[-1]['done']}")
    animate(header, frames, save_path=args.save)


if __name__ == "__main__":
    main()
