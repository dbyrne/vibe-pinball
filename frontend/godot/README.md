# godot frontend

Two scenes:

- `duel.tscn` *(default)* — two-player combat. Both players play their own pinball table; your score widens your opponent's bumpers.
- `main.tscn` — single-table replay viewer for trajectories written by `pinball_sim.recorder.TrajectoryWriter`.

Open `project.godot` in Godot 4 and hit **F5** to start in the duel scene, or use the command line.

## Duel (two-player combat replay)

The duel is **simulated in Python** (the same physics that trains the agent runs the match) and the result is written to a JSONL that the Godot scene plays back. Godot here is a pure renderer — no GDScript physics.

```powershell
# 1. Simulate a match in Python (NN vs NN by default)
python train/run_duel.py
# saves replays/duel.jsonl

# Use a random table that the trained policy plays well — much longer matches
# than the bumper-augmented default_machine, where the current policy drains fast.
python train/run_duel.py --machine-seed 8 --out replays/duel_m8.jsonl

# Other matchups:
python train/run_duel.py --p1 nn --p2 random --seed 7
python train/run_duel.py --p1 nn-det --p2 nn --machine-seed 14

# 2. Watch in Godot (loads frontend/godot/default_duel.jsonl by default)
& "$env:USERPROFILE\Godot_v4.5.1-stable_win64.exe\godot.exe" --path frontend/godot/

# or pass an arbitrary duel jsonl
& "$env:USERPROFILE\Godot_v4.5.1-stable_win64.exe\godot.exe" --path frontend/godot/ -- C:/vibe/pinball/replays/duel_m14.jsonl
```

| key | action |
|---|---|
| space | pause / resume |
| , / . | slow down / speed up *(when playing)* &nbsp; • &nbsp; step backward / forward by one frame *(when paused)* |
| R | restart from frame 0 |
| M | switch to single-table replay viewer |
| Q / Esc | quit |

**Visual cues.** Bumpers pulse and glow on the frame they're hit (closest-bumper-to-ball heuristic from the per-frame `bumper_hits` delta). Each player has a coloured trail behind the ball — cyan for P1, purple for P2 — that fades over the last 24 frames. The lower funnel walls show a faint dashed ghost at their rest position so the rotation under spread is visible. A blue progress bar at the top tracks playback position; a red tick on the bar marks where the match actually ends if it ended early via drain.

**Rules.** Each player has their own table. Score = bumper hits (+5) + alive-time bonus (+1/sec) − drain (−10). Each player's match score drives the *opponent's* `OPPONENT PRESSURE` — at 100% the opponent's *flipper pivots* are pushed apart by `MAX_FLIPPER_SHIFT` (1.5 units) and the **lower funnel walls rotate to track the new pivot positions** (they pivot around their upper anchor and shorten), widening the drain gap. Spread caps at 100% once your opponent reaches `SPREAD_SCORE_FOR_MAX` (default 200) — about 40 bumper hits — so it's a long-game accumulation, not a quick advantage. **First ball to drop loses.** If both players survive `--match-duration` seconds, highest score wins. Bumpers stay put — the spread mechanic is purely about widening the drain.

Interactive (human-vs-NN) play is a future addition; today the Python sim plays both sides offline and Godot replays the match.

## Replay viewer

Run with the replay scene as the entry point. Pass a JSONL file or a folder of JSONLs as a user arg (after `--`); Godot's `--` splits engine args from user args.

```powershell
# default replay (the trained.jsonl bundled into this folder)
& "$env:USERPROFILE\Godot_v4.5.1-stable_win64.exe\godot.exe" --path frontend/godot/ res://main.tscn

# single file
& "$env:USERPROFILE\Godot_v4.5.1-stable_win64.exe\godot.exe" --path frontend/godot/ res://main.tscn -- C:/vibe/pinball/replays/random_seed7.jsonl

# directory of replays — cycle with N/P
& "$env:USERPROFILE\Godot_v4.5.1-stable_win64.exe\godot.exe" --path frontend/godot/ res://main.tscn -- C:/vibe/pinball/replays/evals/
```

You can also press **M** while in the duel scene to jump into the replay viewer.

| key | action |
|-----|--------|
| space | pause / resume |
| , / . | slow down / speed up *(when playing)* &nbsp; • &nbsp; step backward / forward *(when paused)* |
| R | restart from frame 0 |
| N | next replay (directory mode only) |
| P | previous replay (directory mode only) |
| Q / Esc | quit |

The single-table viewer also draws the ball trail and pulses bumpers on hit, with bumper hits inferred from per-frame score jumps (≥1 point above the per-frame alive bonus).

The typical workflow:

```powershell
python train/record_evals.py                # writes replays/evals/eval_*.jsonl
& "$env:USERPROFILE\Godot_v4.5.1-stable_win64.exe\godot.exe" --path frontend/godot/ res://main.tscn -- C:/vibe/pinball/replays/evals/
```

## Refreshing the default replay

After a new training run, copy a rollout into this folder so the project picks it up out of the box:

```powershell
Copy-Item C:/vibe/pinball/replays/trained.jsonl C:/vibe/pinball/frontend/godot/default_replay.jsonl
```

## Verifying without a window

Headless smoke tests — confirm both scenes parse and load:

```powershell
# duel
& "$env:USERPROFILE\Godot_v4.5.1-stable_win64.exe\godot.exe" --headless --path frontend/godot/

# replay viewer
& "$env:USERPROFILE\Godot_v4.5.1-stable_win64.exe\godot.exe" --headless --path frontend/godot/ res://main.tscn
```

Expected output (lines depend on the bundled default replay):

```
duel scene loaded; window=680x640
Replay set: 1 file(s); current: res://default_replay.jsonl (...)
```
