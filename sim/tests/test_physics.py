"""Sanity checks for the physics core."""

import jax
import jax.numpy as jnp

from pinball_sim import default_machine, reset, step


def test_reset_state_within_bounds():
    machine = default_machine()
    s = reset(machine)
    assert 0.0 <= float(s.ball_pos[0]) <= 10.0
    assert 0.0 <= float(s.ball_pos[1]) <= 16.0
    assert not bool(s.done)
    assert float(s.score) == 0.0


def test_ball_falls_under_gravity():
    machine = default_machine()
    s0 = reset(machine)
    no_press = jnp.array([False, False])
    s1 = step(s0, no_press, machine)
    # After one frame the ball should have moved downward.
    assert float(s1.ball_pos[1]) < float(s0.ball_pos[1])
    assert float(s1.ball_vel[1]) < float(s0.ball_vel[1])


def test_floor_or_drain_eventually():
    """With no flippers pressed, the ball must either drain or come to rest below
    its spawn height within a reasonable horizon."""
    machine = default_machine()
    s = reset(machine)
    no_press = jnp.array([False, False])
    for _ in range(600):  # 10 seconds at 60fps
        s = step(s, no_press, machine)
        if bool(s.done):
            break
    assert bool(s.done), "ball did not drain in 10 seconds without flippers"


def test_walls_keep_ball_inside_horizontally():
    """During free fall the ball should never escape past the left/right walls."""
    machine = default_machine()
    s = reset(machine)
    no_press = jnp.array([False, False])
    for _ in range(120):
        s = step(s, no_press, machine)
        x = float(s.ball_pos[0])
        assert -1.0 < x < 11.0, f"ball escaped: x={x}"
        if bool(s.done):
            break


def test_jit_and_vmap():
    """Confirm jit + vmap work without changes — the architectural payoff."""
    machine = default_machine()
    s_single = reset(machine)
    n = 32
    states = jax.tree_util.tree_map(
        lambda x: jnp.broadcast_to(x, (n,) + x.shape),
        s_single,
    )
    actions = jnp.zeros((n, 2), dtype=bool)
    batched = jax.jit(jax.vmap(step, in_axes=(0, 0, None)))
    states_next = batched(states, actions, machine)
    assert states_next.ball_pos.shape == (n, 2)
    assert states_next.ball_vel.shape == (n, 2)
