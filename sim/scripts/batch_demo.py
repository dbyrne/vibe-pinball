"""Vmap throughput benchmark.

Runs N parallel envs for T frames under a random action policy and prints
env-steps/sec. The same step() function works batched without modification —
this is the architectural payoff of writing it in pure JAX.

Usage:
    python scripts/batch_demo.py --n-envs 1024 --frames 600
"""

import argparse
import time

import jax
import jax.numpy as jnp

from pinball_sim import default_machine, reset, step
from pinball_sim.physics import SUBSTEPS


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-envs", type=int, default=1024)
    parser.add_argument("--frames", type=int, default=600)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--press-prob", type=float, default=0.1)
    args = parser.parse_args()

    machine = default_machine()

    batched_step = jax.jit(jax.vmap(step, in_axes=(0, 0, None)))

    # Broadcast the single initial state across the batch.
    state_single = reset(machine)
    states = jax.tree_util.tree_map(
        lambda x: jnp.broadcast_to(x, (args.n_envs,) + x.shape),
        state_single,
    )

    key = jax.random.PRNGKey(args.seed)

    def random_actions(k):
        return jax.random.bernoulli(k, p=args.press_prob, shape=(args.n_envs, 2))

    # Warm up: compile and run one batch
    key, sub = jax.random.split(key)
    states = batched_step(states, random_actions(sub), machine)
    jax.block_until_ready(states.ball_pos)

    t0 = time.perf_counter()
    for _ in range(args.frames):
        key, sub = jax.random.split(key)
        states = batched_step(states, random_actions(sub), machine)
    jax.block_until_ready(states.ball_pos)
    elapsed = time.perf_counter() - t0

    env_steps = args.frames * args.n_envs
    physics_steps = env_steps * SUBSTEPS

    print(f"device: {jax.devices()[0]}")
    print(f"{args.n_envs} envs x {args.frames} frames = {env_steps:,} env-steps")
    print(f"elapsed: {elapsed:.2f}s")
    print(f"throughput: {env_steps / elapsed:,.0f} env-steps/sec")
    print(f"physics substeps: {physics_steps:,}  ({physics_steps / elapsed:,.0f}/sec)")
    print(
        f"alive at end: {float(jnp.mean(~states.done)) * 100:.1f}%  "
        f"avg score: {float(jnp.mean(states.score)):.2f}"
    )


if __name__ == "__main__":
    main()
