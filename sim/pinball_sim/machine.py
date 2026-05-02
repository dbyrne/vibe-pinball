"""Default machine layouts. All Machines have fixed-shape padded geometry so
vmap can batch over heterogeneous tables once we add a random generator.
"""

import jax.numpy as jnp

from .types import Machine

# Capacity for wall segments. Active count is set via wall_mask.
MAX_WALLS = 16
# Capacity for bumpers.
MAX_BUMPERS = 8

# Play area extents (used by the default machine and the renderer).
PLAY_WIDTH = 10.0
PLAY_HEIGHT = 16.0


def _pad_walls(active_segs):
    """active_segs: list of [[x1,y1],[x2,y2]]. Returns (walls, mask) padded to MAX_WALLS."""
    n = len(active_segs)
    walls = jnp.zeros((MAX_WALLS, 2, 2))
    walls = walls.at[:n].set(jnp.asarray(active_segs, dtype=jnp.float32))
    mask = jnp.zeros(MAX_WALLS, dtype=bool).at[:n].set(True)
    return walls, mask


def _pad_bumpers(positions, radii, scores):
    """positions/radii/scores: lists. Returns padded (pos, radius, score, mask)."""
    n = len(positions)
    pos = jnp.zeros((MAX_BUMPERS, 2))
    if n:
        pos = pos.at[:n].set(jnp.asarray(positions, dtype=jnp.float32))
    radius = jnp.zeros(MAX_BUMPERS)
    if n:
        radius = radius.at[:n].set(jnp.asarray(radii, dtype=jnp.float32))
    score = jnp.zeros(MAX_BUMPERS)
    if n:
        score = score.at[:n].set(jnp.asarray(scores, dtype=jnp.float32))
    mask = jnp.zeros(MAX_BUMPERS, dtype=bool).at[:n].set(True)
    return pos, radius, score, mask


def default_machine() -> Machine:
    """A coherent symmetric pinball table. 10 wide x 16 tall.

    Layout (origin bottom-left, +y up):

        chamfer       top wall      chamfer
        ╲            ____________            ╱
         ╲          /            ╲          ╱
          │   ●  (top bumper @ 5,13)  │
          │                            │
          │   ●        ●               │  upper bumper triangle
          │  (3,11)   (7,11)           │
          │     side rails             │
          │   |               |        │
          │                            │
          ╲                            ╱   lower funnel walls
           ╲      ●            ●      ╱   (slingshot bumpers
            ╲   (1.5,4)      (8.5,4) ╱     just inside the funnels)
              ◢◣          ◢◣
              flippers   flippers
        ────────[drain]──────────

    Wall ordering: the duel mechanic relies on indices 3 and 4 being the lower
    funnels (their lower endpoints track the flipper pivots when bumper-spread
    pressure is applied). Other wall indices are free.
    """

    # Box geometry tuned so the corners are chamfered (rounded, not 90°).
    # The chamfer cuts (cx, ch_y) into the corner.
    cx = 1.0       # how far in along the top
    ch_y = 14.0    # how far down on the side wall

    walls = [
        # 0: left wall (lower portion, stops where the chamfer begins)
        [[0.0, 0.0], [0.0, ch_y]],
        # 1: top wall (between the two chamfers)
        [[cx, 16.0], [10.0 - cx, 16.0]],
        # 2: right wall (lower portion)
        [[10.0, ch_y], [10.0, 0.0]],
        # 3: lower-left funnel (CONVENTION: lower endpoint tracks left flipper pivot)
        [[0.0, 4.0], [2.0, 1.5]],
        # 4: lower-right funnel (CONVENTION: lower endpoint tracks right flipper pivot)
        [[10.0, 4.0], [8.0, 1.5]],
        # 5/6: chamfered top corners
        [[0.0, ch_y], [cx, 16.0]],
        [[10.0 - cx, 16.0], [10.0, ch_y]],
        # 7/8: side rails — short walls running parallel-ish to the side walls,
        # carving an "outlane" corridor on each side of the bumper triangle.
        [[1.0, 6.5], [1.6, 10.5]],
        [[9.0, 6.5], [8.4, 10.5]],
    ]
    walls_arr, wall_mask = _pad_walls(walls)

    # Flippers: left and right, mirror-symmetric.
    # Rest: tip at ~25° below horizontal pointing toward center.
    # Active: tip swings ~35° above horizontal.
    flipper_pivot = jnp.array([[2.0, 1.5], [8.0, 1.5]], dtype=jnp.float32)
    flipper_length = jnp.array([2.5, 2.5], dtype=jnp.float32)
    deg = jnp.pi / 180.0
    flipper_rest_angle = jnp.array([-25.0 * deg, jnp.pi + 25.0 * deg], dtype=jnp.float32)
    flipper_active_angle = jnp.array([35.0 * deg, jnp.pi - 35.0 * deg], dtype=jnp.float32)
    flipper_ang_speed = jnp.array([25.0, 25.0], dtype=jnp.float32)  # rad/s

    # Five bumpers: classic 3-bumper top triangle plus two slingshot-style side
    # bumpers right above the flippers. Slingshots sit just inside the funnels
    # so a ball drifting down the side rails gets popped back into play.
    bumper_pos, bumper_radius, bumper_score, bumper_mask = _pad_bumpers(
        positions=[
            [5.0, 13.0],   # 0: top
            [3.0, 11.0],   # 1: upper-left
            [7.0, 11.0],   # 2: upper-right
            [1.7, 4.0],    # 3: left slingshot
            [8.3, 4.0],    # 4: right slingshot
        ],
        radii=[0.55, 0.55, 0.55, 0.45, 0.45],
        scores=[5.0, 5.0, 5.0, 3.0, 3.0],
    )

    return Machine(
        walls=walls_arr,
        wall_mask=wall_mask,
        flipper_pivot=flipper_pivot,
        flipper_length=flipper_length,
        flipper_rest_angle=flipper_rest_angle,
        flipper_active_angle=flipper_active_angle,
        flipper_ang_speed=flipper_ang_speed,
        bumper_pos=bumper_pos,
        bumper_radius=bumper_radius,
        bumper_score=bumper_score,
        bumper_mask=bumper_mask,
        ball_radius=jnp.array(0.3, dtype=jnp.float32),
        spawn_pos=jnp.array([5.0, 14.0], dtype=jnp.float32),
        spawn_vel=jnp.array([0.5, 0.0], dtype=jnp.float32),
        drain_y=jnp.array(0.0, dtype=jnp.float32),
    )
