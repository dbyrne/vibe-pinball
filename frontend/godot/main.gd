extends Node2D

# ----------------------------------------------------------------------------
# pinball replay viewer
#
# Reads JSONL files written by `pinball_sim.recorder.TrajectoryWriter`:
#   line 1:  {"type": "machine", ...}     <- geometry header
#   line 2+: {"type": "frame", ...}       <- per-step state
#
# Single-file mode:
#     godot --path frontend/godot/ -- C:/vibe/pinball/replays/run42.jsonl
#
# Directory mode (cycle through every .jsonl in a folder):
#     godot --path frontend/godot/ -- C:/vibe/pinball/replays/evals/
#   N / P : next / previous replay
#
# Always: space pause, R restart, Q/Escape quit.
# ----------------------------------------------------------------------------

const PLAY_WIDTH := 10.0
const PLAY_HEIGHT := 16.0
const PIXELS_PER_UNIT := 36.0
const MARGIN := Vector2(20, 30)
const TARGET_FPS := 60.0

const TRAIL_LENGTH := 24
const FLASH_DURATION := 0.45
const SPEED_LEVELS := [0.25, 0.5, 1.0, 2.0, 4.0]
# Score delta above this triggers a "bumper hit" flash. Per-frame alive bonus is
# ~0.0167 so anything ≥1.0 is unambiguously a bumper interaction (3 or 5 points).
const HIT_SCORE_DELTA := 1.0

var machine: Dictionary = {}
var frames: Array = []
var frame_idx: int = 0
var time_acc: float = 0.0
var paused: bool = false
var speed_idx: int = 2  # SPEED_LEVELS index — default 1.0x

# One flash timer per bumper, in seconds.
var bumper_flash: PackedFloat32Array = PackedFloat32Array()

var replay_paths: PackedStringArray = PackedStringArray()
var current_replay_idx: int = 0


func _ready() -> void:
	var requested: String = _resolve_replay_path()
	replay_paths = _gather_replay_paths(requested)
	if replay_paths.is_empty():
		push_error("No .jsonl files found at: %s" % requested)
		if _is_headless():
			get_tree().quit(1)
			return

	current_replay_idx = 0
	if not _load_current():
		push_error("Could not load replay: %s" % replay_paths[current_replay_idx])
		if _is_headless():
			get_tree().quit(1)
			return
	_init_bumper_flash()

	print("Replay set: %d file(s); current: %s (%d frames, %d walls, %d bumpers)" % [
		replay_paths.size(),
		replay_paths[current_replay_idx],
		frames.size(),
		int(machine.get("walls", []).size()),
		int(machine.get("bumpers", []).size()),
	])
	if _is_headless():
		get_tree().quit(0)


func _is_headless() -> bool:
	return DisplayServer.get_name() == "headless"


func _resolve_replay_path() -> String:
	# Args after `--` on the godot CLI come back here.
	var args: PackedStringArray = OS.get_cmdline_user_args()
	for a in args:
		if a.ends_with(".jsonl"):
			return a
		# A trailing slash or a non-empty arg that points at an existing dir.
		if a.ends_with("/") or a.ends_with("\\") or DirAccess.dir_exists_absolute(a):
			return a
	return "res://default_replay.jsonl"


func _gather_replay_paths(path: String) -> PackedStringArray:
	var out: PackedStringArray = PackedStringArray()
	if path.ends_with(".jsonl"):
		out.append(path)
		return out
	# Directory mode
	var dir: DirAccess = DirAccess.open(path)
	if dir == null:
		return out
	dir.list_dir_begin()
	var fname := dir.get_next()
	while fname != "":
		if not dir.current_is_dir() and fname.ends_with(".jsonl"):
			out.append(path.rstrip("/\\").path_join(fname))
		fname = dir.get_next()
	dir.list_dir_end()
	# Sort to keep ordering stable and predictable.
	var as_array := Array(out)
	as_array.sort()
	out = PackedStringArray(as_array)
	return out


func _load_current() -> bool:
	machine = {}
	frames = []
	frame_idx = 0
	time_acc = 0.0
	paused = false
	return _load_replay(replay_paths[current_replay_idx])


func _load_replay(path: String) -> bool:
	var file = FileAccess.open(path, FileAccess.READ)
	if file == null:
		return false
	while not file.eof_reached():
		var line: String = file.get_line().strip_edges()
		if line.is_empty():
			continue
		var data = JSON.parse_string(line)
		if typeof(data) != TYPE_DICTIONARY:
			continue
		match data.get("type", ""):
			"machine":
				machine = data
			"frame":
				frames.append(data)
	file.close()
	return frames.size() > 0


func _switch_replay(delta: int) -> void:
	if replay_paths.size() <= 1:
		return
	var n := replay_paths.size()
	current_replay_idx = ((current_replay_idx + delta) % n + n) % n
	if not _load_current():
		push_error("Could not load: %s" % replay_paths[current_replay_idx])
	_init_bumper_flash()
	queue_redraw()


func _init_bumper_flash() -> void:
	var bumpers: Array = machine.get("bumpers", [])
	bumper_flash.resize(bumpers.size())
	bumper_flash.fill(0.0)


func _check_bumper_hit(prev_idx: int, curr_idx: int) -> void:
	if prev_idx < 0 or curr_idx >= frames.size():
		return
	var prev_score: float = float(frames[prev_idx].get("score", 0.0))
	var curr_score: float = float(frames[curr_idx].get("score", 0.0))
	if curr_score - prev_score < HIT_SCORE_DELTA:
		return
	# Score jumped — find the bumper closest to the ball at the hit frame.
	var ball: Array = frames[curr_idx].get("ball_pos", [0.0, 0.0])
	var bumpers: Array = machine.get("bumpers", [])
	var closest: int = -1
	var min_dist: float = INF
	for i in range(bumpers.size()):
		var bp: Array = bumpers[i].get("pos", [0.0, 0.0])
		var dx: float = float(bp[0]) - float(ball[0])
		var dy: float = float(bp[1]) - float(ball[1])
		var d: float = sqrt(dx * dx + dy * dy)
		if d < min_dist:
			min_dist = d
			closest = i
	if closest >= 0 and closest < bumper_flash.size():
		bumper_flash[closest] = FLASH_DURATION


func _process(delta: float) -> void:
	if frames.is_empty():
		return

	# Decay flashes in real time so they fade naturally even while paused.
	for i in range(bumper_flash.size()):
		bumper_flash[i] = max(0.0, bumper_flash[i] - delta)

	if paused:
		return

	var speed_mult: float = SPEED_LEVELS[speed_idx]
	time_acc += delta * speed_mult
	var frame_dt: float = 1.0 / TARGET_FPS
	while time_acc >= frame_dt:
		time_acc -= frame_dt
		var prev: int = frame_idx
		frame_idx = (frame_idx + 1) % frames.size()
		if frame_idx > prev:
			_check_bumper_hit(prev, frame_idx)
		else:
			# Looped — clear flashes for a clean restart.
			bumper_flash.fill(0.0)
	queue_redraw()


func _input(event: InputEvent) -> void:
	if event is InputEventKey and event.pressed and not event.echo:
		match event.keycode:
			KEY_SPACE:
				paused = not paused
				queue_redraw()
			KEY_R:
				frame_idx = 0
				paused = false
				bumper_flash.fill(0.0)
				queue_redraw()
			KEY_COMMA:
				if paused:
					frame_idx = max(0, frame_idx - 1)
				else:
					speed_idx = max(0, speed_idx - 1)
				queue_redraw()
			KEY_PERIOD:
				if paused:
					frame_idx = min(frames.size() - 1, frame_idx + 1)
				else:
					speed_idx = min(SPEED_LEVELS.size() - 1, speed_idx + 1)
				queue_redraw()
			KEY_N:
				_switch_replay(1)
			KEY_P:
				_switch_replay(-1)
			KEY_Q, KEY_ESCAPE:
				get_tree().quit()


func _world_to_screen(p: Vector2) -> Vector2:
	return MARGIN + Vector2(p.x, PLAY_HEIGHT - p.y) * PIXELS_PER_UNIT


func _draw() -> void:
	if machine.is_empty() or frames.is_empty():
		return

	var bg_color := Color("1a1a2e")
	var wall_color := Color.WHITE
	var ball_color := Color("4cc9f0")
	var flipper_color := Color("f72585")
	var drain_color := Color(1.0, 0.3, 0.3, 0.6)
	var hud_color := Color.WHITE

	# Play-area background
	var play_origin: Vector2 = _world_to_screen(Vector2(0.0, PLAY_HEIGHT))
	var play_size: Vector2 = Vector2(PLAY_WIDTH, PLAY_HEIGHT) * PIXELS_PER_UNIT
	draw_rect(Rect2(play_origin, play_size), bg_color, true)

	# Walls
	for w in machine.get("walls", []):
		var p1: Vector2 = _world_to_screen(Vector2(w[0][0], w[0][1]))
		var p2: Vector2 = _world_to_screen(Vector2(w[1][0], w[1][1]))
		draw_line(p1, p2, wall_color, 2.0)

	# Bumpers — pulse and glow when recently hit.
	var bumper_color_base := Color("ffd60a")
	var bumper_color_hot := Color.WHITE
	var bumpers: Array = machine.get("bumpers", [])
	for i in range(bumpers.size()):
		var b: Dictionary = bumpers[i]
		var bp: Vector2 = _world_to_screen(Vector2(b["pos"][0], b["pos"][1]))
		var br: float = float(b["radius"]) * PIXELS_PER_UNIT
		var flash: float = 0.0
		if i < bumper_flash.size():
			flash = bumper_flash[i] / FLASH_DURATION
		var pulse: float = 1.0 + flash * 0.35
		var col := bumper_color_base.lerp(bumper_color_hot, flash * 0.7)
		if flash > 0.0:
			var glow := Color(1.0, 1.0, 1.0, 0.5 * flash)
			draw_circle(bp, br * (1.4 + flash * 0.4), glow)
		draw_circle(bp, br * pulse, col)
		draw_arc(bp, br * pulse, 0.0, TAU, 32, Color.WHITE, 1.0)

	# Drain line
	var drain_y: float = float(machine.get("drain_y", 0.0))
	var drain_p1: Vector2 = _world_to_screen(Vector2(0.0, drain_y))
	var drain_p2: Vector2 = _world_to_screen(Vector2(PLAY_WIDTH, drain_y))
	draw_dashed_line(drain_p1, drain_p2, drain_color, 1.0, 4.0)

	var f: Dictionary = frames[frame_idx]

	# Ball trail — fades behind the ball over the last TRAIL_LENGTH frames.
	var radius_px: float = float(machine.get("ball_radius", 0.3)) * PIXELS_PER_UNIT
	var trail_start: int = max(0, frame_idx - TRAIL_LENGTH + 1)
	for i in range(trail_start, frame_idx):
		var pa_arr: Array = frames[i].get("ball_pos", [5.0, 14.0])
		var pb_arr: Array = frames[i + 1].get("ball_pos", [5.0, 14.0])
		var pa: Vector2 = _world_to_screen(Vector2(pa_arr[0], pa_arr[1]))
		var pb: Vector2 = _world_to_screen(Vector2(pb_arr[0], pb_arr[1]))
		var age: int = frame_idx - i
		var t: float = 1.0 - float(age - 1) / float(TRAIL_LENGTH)
		var trail_col := Color(ball_color.r, ball_color.g, ball_color.b, 0.55 * t)
		var thickness: float = max(1.5, radius_px * 1.5 * t)
		draw_line(pa, pb, trail_col, thickness)

	# Ball
	var ball_pos: Vector2 = _world_to_screen(Vector2(f["ball_pos"][0], f["ball_pos"][1]))
	draw_circle(ball_pos, radius_px, ball_color)
	draw_arc(ball_pos, radius_px, 0.0, TAU, 24, Color.WHITE, 1.0)

	# Flippers
	var pivots = machine.get("flipper_pivot", [[0, 0], [0, 0]])
	var lengths = machine.get("flipper_length", [1.0, 1.0])
	var angles = f.get("flipper_angle", [0.0, 0.0])
	for k in range(2):
		var pivot: Vector2 = Vector2(pivots[k][0], pivots[k][1])
		var length: float = float(lengths[k])
		var angle: float = float(angles[k])
		var tip: Vector2 = pivot + Vector2(cos(angle), sin(angle)) * length
		var p1: Vector2 = _world_to_screen(pivot)
		var p2: Vector2 = _world_to_screen(tip)
		draw_line(p1, p2, flipper_color, 5.0)
		draw_circle(p1, 3.0, flipper_color)

	# HUD
	var action = f.get("action", [false, false])
	var last_frame: Dictionary = frames[frames.size() - 1]
	var alive_at_end: bool = not bool(last_frame.get("done", false))
	var top_line: String = ""
	if replay_paths.size() > 1:
		var fname := replay_paths[current_replay_idx].get_file().get_basename()
		var status := "ALIVE" if alive_at_end else "DRAIN"
		top_line = "[%d/%d] %s  %s  final %+.1f" % [
			current_replay_idx + 1, replay_paths.size(), fname, status,
			float(last_frame.get("score", 0.0)),
		]
	var hud_text: String = "frame %d/%d  score %+.2f  L%s R%s" % [
		int(f.get("frame", 0)), frames.size() - 1, float(f.get("score", 0.0)),
		"#" if bool(action[0]) else "_",
		"#" if bool(action[1]) else "_",
	]
	if bool(f.get("done", false)):
		hud_text += "  DRAIN"
	if paused:
		hud_text += "  [paused]"
	else:
		var sm: float = SPEED_LEVELS[speed_idx]
		if sm != 1.0:
			hud_text += "  %.2fx" % sm

	var font: Font = ThemeDB.fallback_font
	var font_size: int = 14
	if top_line != "":
		draw_string(font, Vector2(MARGIN.x, MARGIN.y - 22), top_line,
			HORIZONTAL_ALIGNMENT_LEFT, -1, font_size, hud_color)
	draw_string(font, Vector2(MARGIN.x, MARGIN.y - 8), hud_text,
		HORIZONTAL_ALIGNMENT_LEFT, -1, font_size, hud_color)
