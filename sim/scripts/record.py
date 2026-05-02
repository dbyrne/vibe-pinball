"""Record one rollout to a JSONL trajectory file.

Usage:
    python scripts/record.py                           # default machine, replays/rollout.jsonl
    python scripts/record.py --random-machine --seed 7
    python scripts/record.py --out C:/vibe/pinball/replays/run42.jsonl --max-frames 1200
"""

import argparse
from pathlib import Path

import jax
import jax.numpy as jnp

from pinball_sim import default_machine, random_machine, reset, step
from pinball_sim.recorder import TrajectoryWriter

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


def reactive_policy(state):
    bx, by = state.ball_pos
    bvy = state.ball_vel[1]
    descending = bvy < 0.0
    low = by < 5.0
    on_left = bx < 5.0
    return jnp.array([descending & low & on_left, descending & low & ~on_left])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out",
        type=str,
        default=str(PROJECT_ROOT / "replays" / "rollout.jsonl"),
    )
    parser.add_argument("--max-frames", type=int, default=600)
    parser.add_argument("--random-machine", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    if args.random_machine:
        machine = random_machine(jax.random.PRNGKey(args.seed))
    else:
        machine = default_machine()

    state = reset(machine)
    no_press = jnp.array([False, False])

    with TrajectoryWriter(args.out, machine) as w:
        w.append(state, no_press)
        for _ in range(args.max_frames):
            action = reactive_policy(state)
            state = step(state, action, machine)
            w.append(state, action)
            if bool(state.done):
                break

    print(
        f"recorded {w.frame} frames to {args.out}  "
        f"(final score {float(state.score):.2f}, done={bool(state.done)})"
    )


if __name__ == "__main__":
    main()
