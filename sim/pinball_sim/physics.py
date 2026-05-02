"""2D pinball physics. Pure-functional JAX so step() jits and vmaps without changes.

Approach
--------
Substepped semi-implicit Euler (gravity -> integrate -> resolve penetrations).
Ball is a circle, walls and flippers are line segments. Collisions are resolved
by pushing the ball out along the contact normal and reflecting the (relative)
normal velocity component. For static walls we run a few iterations of
"resolve deepest penetration" so corners settle correctly without Python loops.

Flippers contribute their rotational velocity at the contact point to the
relative velocity, so a moving flipper transfers energy to the ball.
"""

import jax
import jax.numpy as jnp

from .types import Machine, State

# Sim constants. Tuned for fun pinball gameplay, not realism.
GRAVITY = jnp.array([0.0, -20.0])
FRAME_DT = 1.0 / 60.0
SUBSTEPS = 8
SUB_DT = FRAME_DT / SUBSTEPS
WALL_RESTITUTION = 0.75
FLIPPER_RESTITUTION = 0.5
BUMPER_RESTITUTION = 1.1  # > 1 -> bumpers add a small kick of energy on hit
ALIVE_REWARD_PER_SEC = 1.0
DRAIN_PENALTY = 10.0
WALL_RESOLVE_ITERS = 3


def _closest_points_on_segments(p, segs):
    """For point p (2,) and segs (N, 2, 2), return (N, 2) closest points."""
    a = segs[:, 0]
    b = segs[:, 1]
    ab = b - a
    ap = p - a
    denom = jnp.sum(ab * ab, axis=-1) + 1e-9
    t = jnp.sum(ap * ab, axis=-1) / denom
    t = jnp.clip(t, 0.0, 1.0)
    return a + t[:, None] * ab


def _resolve_walls(pos, vel, radius, segs, mask):
    """Iteratively resolve ball vs. static segments. Picks deepest penetration each pass."""

    def body(carry, _):
        p, v = carry
        cp = _closest_points_on_segments(p, segs)
        delta = p - cp
        dist = jnp.linalg.norm(delta, axis=-1)
        pen = jnp.where(mask, jnp.maximum(radius - dist, 0.0), 0.0)
        i = jnp.argmax(pen)
        d = dist[i]
        n_default = jnp.array([0.0, 1.0])
        n = jnp.where(d > 1e-6, delta[i] / (d + 1e-9), n_default)
        push = pen[i]
        new_p = p + n * push
        vn = jnp.dot(v, n)
        reflect = (push > 0) & (vn < 0)
        new_v = jnp.where(reflect, v - (1.0 + WALL_RESTITUTION) * vn * n, v)
        return (new_p, new_v), None

    (p_out, v_out), _ = jax.lax.scan(body, (pos, vel), None, length=WALL_RESOLVE_ITERS)
    return p_out, v_out


def _resolve_flippers(pos, vel, radius, pivot, length, angle, ang_vel):
    """Ball vs. two flipper segments. Imparts flipper rotational velocity at contact."""
    direction = jnp.stack([jnp.cos(angle), jnp.sin(angle)], axis=-1)  # (2, 2)
    tip = pivot + direction * length[:, None]                        # (2, 2)
    a = pivot
    b = tip
    ab = b - a
    ap = pos[None, :] - a
    denom = jnp.sum(ab * ab, axis=-1) + 1e-9
    t = jnp.sum(ap * ab, axis=-1) / denom
    t_clip = jnp.clip(t, 0.0, 1.0)
    cp = a + t_clip[:, None] * ab           # (2, 2)
    delta = pos[None, :] - cp               # (2, 2)
    dist = jnp.linalg.norm(delta, axis=-1)  # (2,)
    pen = jnp.maximum(radius - dist, 0.0)

    # Velocity at contact point on a body rotating around `pivot`:
    # for a point at offset r, the velocity is ang_vel * perp(r) where perp((x,y)) = (-y, x).
    r = cp - pivot
    perp = jnp.stack([-r[:, 1], r[:, 0]], axis=-1)
    contact_vel = perp * ang_vel[:, None]

    i = jnp.argmax(pen)
    d = dist[i]
    n_default = jnp.array([0.0, 1.0])
    n = jnp.where(d > 1e-6, delta[i] / (d + 1e-9), n_default)
    push = pen[i]
    new_p = pos + n * push

    rel_v = vel - contact_vel[i]
    vn_rel = jnp.dot(rel_v, n)
    reflect = (push > 0) & (vn_rel < 0)
    # Reflect the relative velocity, leave the contact-point velocity term alone
    # (i.e. the ball gains the flipper's tangential motion through the rel-velocity reflection).
    new_v = jnp.where(reflect, vel - (1.0 + FLIPPER_RESTITUTION) * vn_rel * n, vel)
    return new_p, new_v


def _resolve_bumpers(pos, vel, ball_radius, bumper_pos, bumper_radius, bumper_mask, bumper_score):
    """Ball vs. circular bumpers. One contact resolved per substep; with enough
    substeps that's fine. Returns (new_pos, new_vel, score_delta)."""
    delta = pos[None, :] - bumper_pos                      # (M, 2)
    dist = jnp.linalg.norm(delta, axis=-1)                 # (M,)
    sum_radius = ball_radius + bumper_radius
    pen = jnp.where(bumper_mask, jnp.maximum(sum_radius - dist, 0.0), 0.0)

    i = jnp.argmax(pen)
    d = dist[i]
    n_default = jnp.array([0.0, 1.0])
    n = jnp.where(d > 1e-6, delta[i] / (d + 1e-9), n_default)
    push = pen[i]
    new_p = pos + n * push

    vn = jnp.dot(vel, n)
    reflect = (push > 0) & (vn < 0)
    new_v = jnp.where(reflect, vel - (1.0 + BUMPER_RESTITUTION) * vn * n, vel)
    score_delta = jnp.where(reflect, bumper_score[i], 0.0)
    return new_p, new_v, score_delta


def _update_flippers(state, action, machine, sub_dt):
    """Move each flipper toward its rest-or-active angle at max angular speed."""
    target = jnp.where(action, machine.flipper_active_angle, machine.flipper_rest_angle)
    diff = target - state.flipper_angle
    max_step = machine.flipper_ang_speed * sub_dt
    delta = jnp.clip(diff, -max_step, max_step)
    new_angle = state.flipper_angle + delta
    actual_ang_vel = delta / sub_dt
    return new_angle, actual_ang_vel


def _substep(state, action, machine):
    new_angle, actual_ang_vel = _update_flippers(state, action, machine, SUB_DT)

    # Integrate ball
    new_vel = state.ball_vel + GRAVITY * SUB_DT
    new_pos = state.ball_pos + new_vel * SUB_DT

    # Resolve collisions
    new_pos, new_vel = _resolve_walls(
        new_pos, new_vel, machine.ball_radius, machine.walls, machine.wall_mask
    )
    new_pos, new_vel = _resolve_flippers(
        new_pos,
        new_vel,
        machine.ball_radius,
        machine.flipper_pivot,
        machine.flipper_length,
        new_angle,
        actual_ang_vel,
    )
    new_pos, new_vel, bumper_score_delta = _resolve_bumpers(
        new_pos,
        new_vel,
        machine.ball_radius,
        machine.bumper_pos,
        machine.bumper_radius,
        machine.bumper_mask,
        machine.bumper_score,
    )
    bumper_hit_now = (bumper_score_delta > 0) & ~state.done
    new_bumper_hits = state.bumper_hits + bumper_hit_now.astype(jnp.int32)

    drained_now = (new_pos[1] < machine.drain_y) & ~state.done
    new_done = state.done | (new_pos[1] < machine.drain_y)
    base_reward = jnp.where(
        state.done,
        0.0,
        jnp.where(drained_now, -DRAIN_PENALTY, ALIVE_REWARD_PER_SEC * SUB_DT),
    )
    bumper_reward = jnp.where(state.done, 0.0, bumper_score_delta)
    new_score = state.score + base_reward + bumper_reward

    return State(
        ball_pos=new_pos,
        ball_vel=new_vel,
        flipper_angle=new_angle,
        flipper_ang_vel=actual_ang_vel,
        score=new_score,
        bumper_hits=new_bumper_hits,
        t=state.t + SUB_DT,
        done=new_done,
    )


@jax.jit
def step(state: State, action: jnp.ndarray, machine: Machine) -> State:
    """Advance one frame (= SUBSTEPS substeps).

    action: (2,) bool — (left_pressed, right_pressed).
    """

    def body(s, _):
        return _substep(s, action, machine), None

    new_state, _ = jax.lax.scan(body, state, None, length=SUBSTEPS)
    return new_state


def reset(machine: Machine) -> State:
    return State(
        ball_pos=machine.spawn_pos,
        ball_vel=machine.spawn_vel,
        flipper_angle=machine.flipper_rest_angle,
        flipper_ang_vel=jnp.zeros(2),
        score=jnp.array(0.0),
        bumper_hits=jnp.array(0, dtype=jnp.int32),
        t=jnp.array(0.0),
        done=jnp.array(False),
    )
