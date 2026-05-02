# frontend

Godot 4 project lives in `godot/`. See `godot/README.md` for how to run it.

Two intended modes:

- **Watch the NN** *(implemented)* — `godot/` reads recorded state trajectories from `../replays/*.jsonl` and animates them. No Python dependency at runtime for this mode.
- **Play yourself** *(TBD)* — Godot launches the Python sim as a subprocess and exchanges actions/state over stdin/stdout (or a local socket). Human and agent see the same physics.

Render-only loop reads `(ball_pos, flipper_angle, score, done)` per frame; the sim core in `../sim/` is the source of truth for geometry.
