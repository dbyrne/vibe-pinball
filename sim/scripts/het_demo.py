"""Heterogeneous-vmap demo.

Generates N random machines, renders a gallery PNG so we can eyeball them,
then runs vmap(step) over independently-shaped tables to confirm the padded
geometry approach actually batches.

Usage:
    python scripts/het_demo.py --n-envs 1024 --frames 600
    python scripts/het_demo.py --gallery replays/machines.png --gallery-rows 2 --gallery-cols 4
"""

import argparse
import time

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np

from pinball_sim import random_machine, reset, step
from pinball_sim.machine import PLAY_HEIGHT, PLAY_WIDTH
from pinball_sim.physics import SUBSTEPS


def render_gallery(machines, path: str, rows: int, cols: int):
    """machines: a Machine pytree where every leaf has a leading batch axis."""
    fig, axes = plt.subplots(rows, cols, figsize=(2.2 * cols, 3.4 * rows))
    axes = np.atleast_2d(axes).reshape(rows, cols)
    walls_b = np.asarray(machines.walls)            # (N, MAX, 2, 2)
    mask_b = np.asarray(machines.wall_mask)         # (N, MAX)
    pivot_b = np.asarray(machines.flipper_pivot)    # (N, 2, 2)
    length_b = np.asarray(machines.flipper_length)  # (N, 2)
    rest_b = np.asarray(machines.flipper_rest_angle)
    spawn_b = np.asarray(machines.spawn_pos)
    drain_b = np.asarray(machines.drain_y)
    bpos_b = np.asarray(machines.bumper_pos)        # (N, MAX_BUMPERS, 2)
    brad_b = np.asarray(machines.bumper_radius)     # (N, MAX_BUMPERS)
    bmask_b = np.asarray(machines.bumper_mask)      # (N, MAX_BUMPERS)
    n = walls_b.shape[0]

    for idx, ax in enumerate(axes.flat):
        if idx >= n:
            ax.axis("off")
            continue
        ax.set_xlim(-0.5, PLAY_WIDTH + 0.5)
        ax.set_ylim(-1.0, PLAY_HEIGHT + 0.5)
        ax.set_aspect("equal")
        ax.set_facecolor("#1a1a2e")
        ax.set_xticks([])
        ax.set_yticks([])
        for i, active in enumerate(mask_b[idx]):
            if active:
                ax.plot(
                    [walls_b[idx, i, 0, 0], walls_b[idx, i, 1, 0]],
                    [walls_b[idx, i, 0, 1], walls_b[idx, i, 1, 1]],
                    color="white",
                    linewidth=1.5,
                )
        for i, active in enumerate(bmask_b[idx]):
            if active:
                ax.add_patch(plt.Circle(
                    (bpos_b[idx, i, 0], bpos_b[idx, i, 1]),
                    brad_b[idx, i], facecolor="#ffd60a", edgecolor="white", linewidth=0.8,
                ))
        for k in range(2):
            tip_x = pivot_b[idx, k, 0] + length_b[idx, k] * np.cos(rest_b[idx, k])
            tip_y = pivot_b[idx, k, 1] + length_b[idx, k] * np.sin(rest_b[idx, k])
            ax.plot(
                [pivot_b[idx, k, 0], tip_x],
                [pivot_b[idx, k, 1], tip_y],
                color="#f72585",
                linewidth=3,
                solid_capstyle="round",
            )
        ax.plot(spawn_b[idx, 0], spawn_b[idx, 1], "o", color="#4cc9f0", markersize=5)
        ax.axhline(float(drain_b[idx]), color="red", linestyle="--", alpha=0.4, linewidth=0.8)
        ax.set_title(f"machine {idx}", fontsize=8, color="black")

    fig.suptitle(f"random_machine() — {n} samples", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"saved gallery to {path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-envs", type=int, default=1024)
    parser.add_argument("--frames", type=int, default=600)
    parser.add_argument("--n-extra", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--press-prob", type=float, default=0.1)
    parser.add_argument("--gallery", type=str, default=None, help="save sample-table grid here")
    parser.add_argument("--gallery-rows", type=int, default=2)
    parser.add_argument("--gallery-cols", type=int, default=4)
    args = parser.parse_args()

    key = jax.random.PRNGKey(args.seed)
    machine_keys = jax.random.split(key, args.n_envs)
    machines = jax.vmap(lambda k: random_machine(k, n_extra=args.n_extra))(machine_keys)
    states = jax.vmap(reset)(machines)

    if args.gallery:
        n_gallery = args.gallery_rows * args.gallery_cols
        sample = jax.tree_util.tree_map(lambda x: x[:n_gallery], machines)
        render_gallery(sample, args.gallery, args.gallery_rows, args.gallery_cols)

    batched_step = jax.jit(jax.vmap(step, in_axes=(0, 0, 0)))

    def random_actions(k):
        return jax.random.bernoulli(k, p=args.press_prob, shape=(args.n_envs, 2))

    # Warm up: compile
    key, sub = jax.random.split(key)
    states = batched_step(states, random_actions(sub), machines)
    jax.block_until_ready(states.ball_pos)

    t0 = time.perf_counter()
    for _ in range(args.frames):
        key, sub = jax.random.split(key)
        states = batched_step(states, random_actions(sub), machines)
    jax.block_until_ready(states.ball_pos)
    elapsed = time.perf_counter() - t0

    env_steps = args.frames * args.n_envs
    physics_steps = env_steps * SUBSTEPS

    print(f"device: {jax.devices()[0]}")
    print(f"{args.n_envs} unique tables x {args.frames} frames = {env_steps:,} env-steps")
    print(f"elapsed: {elapsed:.2f}s")
    print(f"throughput: {env_steps / elapsed:,.0f} env-steps/sec")
    print(f"physics substeps: {physics_steps:,}  ({physics_steps / elapsed:,.0f}/sec)")
    print(
        f"alive at end: {float(jnp.mean(~states.done)) * 100:.1f}%  "
        f"avg score: {float(jnp.mean(states.score)):.2f}"
    )


if __name__ == "__main__":
    main()
