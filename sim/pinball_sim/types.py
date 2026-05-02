"""Core data types. NamedTuple-based pytrees so they jit / vmap natively."""

from typing import NamedTuple

import jax.numpy as jnp


class State(NamedTuple):
    """Mutable per-step simulation state."""

    ball_pos: jnp.ndarray        # (2,)  ball center xy
    ball_vel: jnp.ndarray        # (2,)  ball velocity
    flipper_angle: jnp.ndarray   # (2,)  left, right — radians from +x axis, CCW
    flipper_ang_vel: jnp.ndarray # (2,)  measured after clamping (used for collision response)
    score: jnp.ndarray           # ()    float reward accumulator
    bumper_hits: jnp.ndarray     # ()    int — total bumper collisions this episode
    t: jnp.ndarray               # ()    sim time elapsed (seconds)
    done: jnp.ndarray            # ()    bool — true once the ball has drained


class Machine(NamedTuple):
    """Static table layout. All array shapes are fixed so vmap can batch over heterogeneous tables via masks."""

    # Wall segments. Each row is (start_xy, end_xy). Inactive rows are masked out.
    walls: jnp.ndarray           # (N_WALLS, 2, 2)
    wall_mask: jnp.ndarray       # (N_WALLS,) bool — true means segment participates in collisions

    # Flipper geometry — exactly two flippers (left, right).
    flipper_pivot: jnp.ndarray         # (2, 2)
    flipper_length: jnp.ndarray        # (2,)
    flipper_rest_angle: jnp.ndarray    # (2,) radians
    flipper_active_angle: jnp.ndarray  # (2,) radians
    flipper_ang_speed: jnp.ndarray     # (2,) max angular speed when toggling (rad/s)

    # Bumpers — circular obstacles. Active count is set via bumper_mask.
    bumper_pos: jnp.ndarray      # (N_BUMPERS, 2)
    bumper_radius: jnp.ndarray   # (N_BUMPERS,)
    bumper_score: jnp.ndarray    # (N_BUMPERS,) — score awarded per hit
    bumper_mask: jnp.ndarray     # (N_BUMPERS,) bool

    # Ball
    ball_radius: jnp.ndarray     # ()
    spawn_pos: jnp.ndarray       # (2,)
    spawn_vel: jnp.ndarray       # (2,)

    # Bounds
    drain_y: jnp.ndarray         # () — y below which ball is considered drained
