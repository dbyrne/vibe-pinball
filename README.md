# pinball

Train a neural network to play randomly generated pinball machines.

## Architecture

- `sim/` — JAX-based 2D pinball physics simulator. Pure functional, jit/vmap friendly. Designed for batched headless training (thousands of envs in parallel on one GPU) and exact-physics replay.
- `frontend/` — Godot 4 frontend (TBD). Two modes:
  - **Play yourself**: Godot calls into the sim core via subprocess so the human plays the same physics as the agent.
  - **Watch the NN**: Godot replays recorded state trajectories from `replays/`.
- `train/` — RL training scripts (TBD).
- `replays/` — recorded games for playback in the frontend.

## Why this stack

For 2D pinball with randomly-generated table geometry, off-the-shelf GPU physics frameworks (Isaac Lab, Brax, MuJoCo MJX) lose much of their batching benefit since each env has different geometry. A custom JAX sim using padded/masked geometry vmaps cleanly across heterogeneous tables and gets us 10k+ parallel envs on one GPU once we're ready.

## Sim quickstart

```powershell
cd sim
pip install -e .
python scripts/demo.py        # animate one rollout
python scripts/batch_demo.py  # vmap throughput benchmark
```

JAX runs on CPU on Windows out of the box. For GPU, use WSL2 + the CUDA wheels (`pip install -U "jax[cuda12]"`).
