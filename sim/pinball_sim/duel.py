"""Two-player pinball duel.

Both players play their own table simultaneously. Each player's match score
drives the OPPONENT's flipper spread — the opponent's flipper *pivots* slide
outward toward the side walls, widening the drain gap and making it harder
to keep the ball alive.

Match-end rule: the **first ball to drop loses**. Both players surviving the
full MATCH_DURATION goes to a score-decision (highest match score wins).

Pure-JAX so the inner duel_step jits and could later be vmapped over a batch of
duels for self-play training.
"""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from .machine import PLAY_WIDTH
from .physics import FRAME_DT, reset, step
from .types import Machine, State

# Game constants.
# Spread is driven purely by the OPPONENT's bumper-hit count — no time/alive
# component, just clean physical interactions. 200 hits → 100% spread, so each
# hit moves the spread by exactly 0.5 percentage points. The match must run for
# a sustained number of bumper hits before the spread becomes meaningfully
# disabling.
HITS_FOR_FULL_SPREAD: int = 200
MAX_SPREAD: float = 1.0
DEFAULT_MATCH_DURATION: float = 60.0  # seconds
# Maximum extra horizontal offset added to each flipper pivot at spread=1.
# Pivots normally sit at (2.0, 1.5) and (8.0, 1.5); at full spread they end up
# near (0.5, 1.5) and (9.5, 1.5), tripling the drain gap between flipper tips.
MAX_FLIPPER_SHIFT: float = 1.5
_PIVOT_X_MIN: float = 0.5
_PIVOT_X_MAX: float = PLAY_WIDTH - 0.5

# Convention used by default_machine() and random_machine(): walls 0-2 are the
# outer box (left/top/right), walls 3 and 4 are the lower funnels whose lower
# endpoints rest at the left and right flipper pivots respectively. apply_spread
# moves those endpoints along with the pivots so the funnels stay attached.
_LEFT_FUNNEL_IDX: int = 3
_RIGHT_FUNNEL_IDX: int = 4


class DuelState(NamedTuple):
    """Snapshot of a duel after some number of frames."""

    state_p1: State
    state_p2: State
    match_score_p1: jnp.ndarray  # cumulative game score, persists across ball resets
    match_score_p2: jnp.ndarray
    drops_p1: jnp.ndarray        # int — number of balls drained
    drops_p2: jnp.ndarray
    elapsed: jnp.ndarray         # seconds


def apply_spread(machine: Machine, spread: jnp.ndarray) -> Machine:
    """Spread the flipper pivots horizontally outward and rotate the lower
    funnel walls so they stay attached to the new pivot positions.

    spread is expected to be in [0, 1]. spread=0 leaves the rest layout
    untouched; spread=1 shifts each pivot MAX_FLIPPER_SHIFT units further away
    from PLAY_WIDTH/2 (clamped to [_PIVOT_X_MIN, _PIVOT_X_MAX]). The flipper
    tips follow the pivots, so a wider spread means a wider drain gap. Walls 3
    and 4 (the lower funnels) pivot around their upper anchor and shorten.

    Bumpers stay put — the mechanic is purely about widening the drain.
    """
    cx = PLAY_WIDTH / 2.0
    direction = jnp.sign(machine.flipper_pivot[:, 0] - cx)
    delta_x = direction * spread * MAX_FLIPPER_SHIFT
    new_x = jnp.clip(machine.flipper_pivot[:, 0] + delta_x, _PIVOT_X_MIN, _PIVOT_X_MAX)
    new_pivot = machine.flipper_pivot.at[:, 0].set(new_x)

    # Funnel walls track the pivots: only the lower endpoint's x changes,
    # the upper anchor (e.g. (0, 4) and (PLAY_WIDTH, 4)) stays fixed and
    # the wall rotates around it.
    new_walls = machine.walls
    new_walls = new_walls.at[_LEFT_FUNNEL_IDX, 1, 0].set(new_x[0])
    new_walls = new_walls.at[_RIGHT_FUNNEL_IDX, 1, 0].set(new_x[1])

    return machine._replace(flipper_pivot=new_pivot, walls=new_walls)


def duel_reset(machine_p1: Machine, machine_p2: Machine) -> DuelState:
    return DuelState(
        state_p1=reset(machine_p1),
        state_p2=reset(machine_p2),
        match_score_p1=jnp.array(0.0, dtype=jnp.float32),
        match_score_p2=jnp.array(0.0, dtype=jnp.float32),
        drops_p1=jnp.array(0, dtype=jnp.int32),
        drops_p2=jnp.array(0, dtype=jnp.int32),
        elapsed=jnp.array(0.0, dtype=jnp.float32),
    )


def _spread_for_hits(hits: jnp.ndarray) -> jnp.ndarray:
    return jnp.clip(hits.astype(jnp.float32) / float(HITS_FOR_FULL_SPREAD), 0.0, MAX_SPREAD)


def duel_step(duel_state: DuelState, machine_p1: Machine, machine_p2: Machine,
              action_p1: jnp.ndarray, action_p2: jnp.ndarray):
    """Advance the duel by one frame.

    Returns (new_duel_state, eff_machine_p1, eff_machine_p2) where the effective
    machines have the spread already applied. The recorder uses those effective
    machines so the JSONL contains the actually-collided-against flipper pivot
    positions rather than the rest layout.

    Spread on each side is driven purely by the OPPONENT's bumper-hit count
    (state.bumper_hits) — no contribution from alive-time or score. So the
    only way to widen your opponent's drain gap is to physically rack up
    bumper interactions on your own table.

    No auto-reset: once a player's ball drains, state.done stays True and the
    caller is expected to end the match. The drops_* counters are kept for
    bookkeeping but won't exceed 1 in normal play.
    """
    spread_p1 = _spread_for_hits(duel_state.state_p2.bumper_hits)
    spread_p2 = _spread_for_hits(duel_state.state_p1.bumper_hits)

    eff_m1 = apply_spread(machine_p1, spread_p1)
    eff_m2 = apply_spread(machine_p2, spread_p2)

    new_state_p1 = step(duel_state.state_p1, action_p1, eff_m1)
    new_state_p2 = step(duel_state.state_p2, action_p2, eff_m2)

    delta_p1 = new_state_p1.score - duel_state.state_p1.score
    delta_p2 = new_state_p2.score - duel_state.state_p2.score

    drop_p1 = (~duel_state.state_p1.done) & new_state_p1.done
    drop_p2 = (~duel_state.state_p2.done) & new_state_p2.done

    return (
        DuelState(
            state_p1=new_state_p1,
            state_p2=new_state_p2,
            match_score_p1=duel_state.match_score_p1 + delta_p1,
            match_score_p2=duel_state.match_score_p2 + delta_p2,
            drops_p1=duel_state.drops_p1 + drop_p1.astype(jnp.int32),
            drops_p2=duel_state.drops_p2 + drop_p2.astype(jnp.int32),
            elapsed=duel_state.elapsed + FRAME_DT,
        ),
        eff_m1,
        eff_m2,
    )
