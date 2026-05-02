"""Run one rollout under a reactive policy and animate it with matplotlib.

Usage:
    python scripts/demo.py                # interactive matplotlib window
    python scripts/demo.py --save out.gif # save animation to GIF
"""

import argparse

import jax.numpy as jnp
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation

from pinball_sim import default_machine, reset, step
from pinball_sim.machine import PLAY_HEIGHT, PLAY_WIDTH


def reactive_policy(state, machine):
    """Press the flipper on the side the ball is currently dropping toward."""
    bx, by = state.ball_pos
    bvy = state.ball_vel[1]
    descending = bvy < 0.0
    low_zone = by < 5.0
    on_left = bx < 5.0
    return jnp.array([descending & low_zone & on_left, descending & low_zone & ~on_left])


def rollout(max_frames: int):
    machine = default_machine()
    state = reset(machine)
    states = [state]
    for _ in range(max_frames):
        action = reactive_policy(state, machine)
        state = step(state, action, machine)
        states.append(state)
        if bool(state.done):
            break
    return machine, states


def animate(machine, states, save_path=None):
    fig, ax = plt.subplots(figsize=(5, 8))
    ax.set_xlim(-0.5, PLAY_WIDTH + 0.5)
    ax.set_ylim(-1.0, PLAY_HEIGHT + 0.5)
    ax.set_aspect("equal")
    ax.set_facecolor("#1a1a2e")

    walls = np.asarray(machine.walls)
    mask = np.asarray(machine.wall_mask)
    for i, active in enumerate(mask):
        if active:
            ax.plot(
                [walls[i, 0, 0], walls[i, 1, 0]],
                [walls[i, 0, 1], walls[i, 1, 1]],
                color="white",
                linewidth=2,
            )
    bumper_pos = np.asarray(machine.bumper_pos)
    bumper_radius = np.asarray(machine.bumper_radius)
    bumper_mask = np.asarray(machine.bumper_mask)
    for i, active in enumerate(bumper_mask):
        if active:
            ax.add_patch(mpatches.Circle(
                (bumper_pos[i, 0], bumper_pos[i, 1]),
                bumper_radius[i], facecolor="#ffd60a", edgecolor="white", linewidth=1.0,
            ))
    ax.axhline(float(machine.drain_y), color="red", linestyle="--", alpha=0.5, linewidth=1)

    ball_radius = float(machine.ball_radius)
    ball_patch = mpatches.Circle((0, -10), ball_radius, facecolor="#4cc9f0", edgecolor="white")
    ax.add_patch(ball_patch)

    flipper_lines = [
        ax.plot([], [], color="#f72585", linewidth=5, solid_capstyle="round")[0]
        for _ in range(2)
    ]
    pivot_dots = ax.plot(
        np.asarray(machine.flipper_pivot)[:, 0],
        np.asarray(machine.flipper_pivot)[:, 1],
        "o",
        color="#f72585",
    )
    title = ax.set_title("")

    pivot = np.asarray(machine.flipper_pivot)
    length = np.asarray(machine.flipper_length)

    def update(frame):
        s = states[frame]
        ball_patch.center = (float(s.ball_pos[0]), float(s.ball_pos[1]))
        angle = np.asarray(s.flipper_angle)
        for k in range(2):
            tip_x = pivot[k, 0] + length[k] * np.cos(angle[k])
            tip_y = pivot[k, 1] + length[k] * np.sin(angle[k])
            flipper_lines[k].set_data([pivot[k, 0], tip_x], [pivot[k, 1], tip_y])
        title.set_text(
            f"frame {frame}/{len(states) - 1}  "
            f"score {float(s.score):.2f}  "
            f"done {bool(s.done)}"
        )
        return [ball_patch, *flipper_lines, title]

    anim = FuncAnimation(
        fig, update, frames=len(states), interval=1000 / 60, blit=False, repeat=False
    )
    if save_path:
        if save_path.endswith(".gif"):
            anim.save(save_path, fps=60, writer="pillow")
        else:
            anim.save(save_path, fps=60)
        print(f"saved animation to {save_path}")
    else:
        plt.show()
    return anim


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--save", type=str, default=None, help="output path (.gif or .mp4)")
    parser.add_argument("--max-frames", type=int, default=600)
    args = parser.parse_args()

    machine, states = rollout(args.max_frames)
    print(
        f"rollout: {len(states)} frames, "
        f"final score {float(states[-1].score):.2f}, "
        f"done={bool(states[-1].done)}"
    )
    animate(machine, states, save_path=args.save)


if __name__ == "__main__":
    main()
