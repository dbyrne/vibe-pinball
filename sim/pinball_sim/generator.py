"""Random pinball machine generator.

Strategy: every machine gets the same outer box and the same flipper geometry;
the variation lives in extra interior wall segments (slingshots, ramps, dividers).
Keeping flipper geometry fixed across machines means a policy trained on many
machines doesn't have to also learn flipper kinematics from scratch — just the
table layout.

Pads to MAX_WALLS so the resulting Machine has identical pytree structure to
default_machine() and can be vmapped together with other machines.
"""

import jax
import jax.numpy as jnp

from .machine import MAX_BUMPERS, MAX_WALLS, PLAY_HEIGHT, PLAY_WIDTH
from .types import Machine

# Region of the table where it is safe to drop random walls (above the flipper area,
# below the top wall, away from the side walls).
_INTERIOR_X_MIN = 1.5
_INTERIOR_X_MAX = PLAY_WIDTH - 1.5
_INTERIOR_Y_MIN = 5.0
_INTERIOR_Y_MAX = PLAY_HEIGHT - 1.5

_BUMPER_X_MIN = 2.0
_BUMPER_X_MAX = PLAY_WIDTH - 2.0
_BUMPER_Y_MIN = 7.0
_BUMPER_Y_MAX = PLAY_HEIGHT - 2.0
_BUMPER_RADIUS_MIN = 0.4
_BUMPER_RADIUS_MAX = 0.7
_BUMPER_SCORE = 5.0

_BASE_WALLS = jnp.array(
    [
        [[0.0, 0.0], [0.0, PLAY_HEIGHT]],                  # left
        [[0.0, PLAY_HEIGHT], [PLAY_WIDTH, PLAY_HEIGHT]],   # top
        [[PLAY_WIDTH, PLAY_HEIGHT], [PLAY_WIDTH, 0.0]],    # right
        [[0.0, 4.0], [2.0, 1.5]],                          # left lower funnel
        [[PLAY_WIDTH, 4.0], [8.0, 1.5]],                   # right lower funnel
    ],
    dtype=jnp.float32,
)
_N_BASE = _BASE_WALLS.shape[0]


def random_machine(key, n_extra: int = 4, n_bumpers: int = 3,
                   max_seg_length: float = 3.0) -> Machine:
    """Sample a random table. Has the same fixed flippers as default_machine, plus:
        - n_extra random interior wall segments (rest of MAX_WALLS masked off)
        - n_bumpers random circular bumpers (rest of MAX_BUMPERS masked off)
    """
    assert n_extra <= MAX_WALLS - _N_BASE
    assert n_bumpers <= MAX_BUMPERS

    k_center, k_angle, k_length, k_bpos, k_brad = jax.random.split(key, 5)

    # --- walls ---
    centers = jax.random.uniform(
        k_center,
        (n_extra, 2),
        minval=jnp.array([_INTERIOR_X_MIN, _INTERIOR_Y_MIN]),
        maxval=jnp.array([_INTERIOR_X_MAX, _INTERIOR_Y_MAX]),
    )
    angles = jax.random.uniform(k_angle, (n_extra,), minval=0.0, maxval=jnp.pi)
    lengths = jax.random.uniform(k_length, (n_extra,), minval=0.5, maxval=max_seg_length)

    half = 0.5 * lengths
    dx = half * jnp.cos(angles)
    dy = half * jnp.sin(angles)
    a = centers - jnp.stack([dx, dy], axis=-1)
    b = centers + jnp.stack([dx, dy], axis=-1)
    extra = jnp.stack([a, b], axis=1)  # (n_extra, 2, 2)

    walls = jnp.zeros((MAX_WALLS, 2, 2), dtype=jnp.float32)
    walls = walls.at[:_N_BASE].set(_BASE_WALLS)
    walls = walls.at[_N_BASE : _N_BASE + n_extra].set(extra)
    wall_mask = jnp.zeros(MAX_WALLS, dtype=bool).at[: _N_BASE + n_extra].set(True)

    # --- bumpers ---
    b_pos = jax.random.uniform(
        k_bpos,
        (n_bumpers, 2),
        minval=jnp.array([_BUMPER_X_MIN, _BUMPER_Y_MIN]),
        maxval=jnp.array([_BUMPER_X_MAX, _BUMPER_Y_MAX]),
    )
    b_rad = jax.random.uniform(k_brad, (n_bumpers,),
                               minval=_BUMPER_RADIUS_MIN, maxval=_BUMPER_RADIUS_MAX)

    bumper_pos = jnp.zeros((MAX_BUMPERS, 2), dtype=jnp.float32).at[:n_bumpers].set(b_pos)
    bumper_radius = jnp.zeros(MAX_BUMPERS, dtype=jnp.float32).at[:n_bumpers].set(b_rad)
    bumper_score = jnp.zeros(MAX_BUMPERS, dtype=jnp.float32).at[:n_bumpers].set(_BUMPER_SCORE)
    bumper_mask = jnp.zeros(MAX_BUMPERS, dtype=bool).at[:n_bumpers].set(True)

    deg = jnp.pi / 180.0
    return Machine(
        walls=walls,
        wall_mask=wall_mask,
        flipper_pivot=jnp.array([[2.0, 1.5], [8.0, 1.5]], dtype=jnp.float32),
        flipper_length=jnp.array([2.5, 2.5], dtype=jnp.float32),
        flipper_rest_angle=jnp.array([-25.0 * deg, jnp.pi + 25.0 * deg], dtype=jnp.float32),
        flipper_active_angle=jnp.array([35.0 * deg, jnp.pi - 35.0 * deg], dtype=jnp.float32),
        flipper_ang_speed=jnp.array([25.0, 25.0], dtype=jnp.float32),
        bumper_pos=bumper_pos,
        bumper_radius=bumper_radius,
        bumper_score=bumper_score,
        bumper_mask=bumper_mask,
        ball_radius=jnp.array(0.3, dtype=jnp.float32),
        spawn_pos=jnp.array([5.0, 14.0], dtype=jnp.float32),
        spawn_vel=jnp.array([0.5, 0.0], dtype=jnp.float32),
        drain_y=jnp.array(0.0, dtype=jnp.float32),
    )
