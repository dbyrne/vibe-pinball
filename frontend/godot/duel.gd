extends Node2D

# ============================================================================
# pinball duel — replay viewer
#
# Pure renderer for duel JSONLs produced by `train/run_duel.py`. No physics
# happens in Godot; the Python sim is the source of truth, and each frame
# carries the ball/flipper/wall positions for both players plus the per-side
# spread.
#
# Visual additions over the bare renderer:
#   - Fading ball trail (last TRAIL_LENGTH frames)
#   - Bumper hit flash — bumpers pulse the frame they're struck (closest-to-ball
#     match against per-frame bumper_hits delta)
#   - Funnel ghost — faint dashed outlines of the rest funnel walls so you can
#     see how far they've rotated under spread
#   - Match-time progress bar at the top
#   - Speed control: COMMA/PERIOD slow/speed playback (or step frames when paused)
#
# JSONL layout:
#   line 1   {"type": "duel_machine",  "p1": {walls_rest, bumpers, ...},
#                                      "p2": {...}, "match_duration": 60.0, ...}
#   line 2+  {"type": "duel_frame", "elapsed": ..., "match_scores": [s1, s2],
#             "spread": [s1, s2], "p1": {ball_pos, flipper_angle, walls,
#             bumper_hits, ...}, "p2": {...}}
#
# Default replay path: res://default_duel.jsonl
# Override:           godot --path frontend/godot/ -- C:/path/to/duel.jsonl
#
# Hotkeys:
#   space    pause / resume
#   ,  / .   slow down / speed up    (when playing)
#            step backward / forward (when paused)
#   R        restart
#   M        switch to single-table replay viewer
#   Q / Esc  quit
# ============================================================================

const PIXELS_PER_UNIT := 30.0
const TABLE_MARGIN := Vector2(20.0, 80.0)
const TABLE_GAP := 40.0
const TARGET_FPS := 60.0

const TRAIL_LENGTH := 24                # how many past frames make up the ball trail
const FLASH_DURATION := 0.45            # seconds a bumper stays glowing after a hit
const POPUP_DURATION := 0.8             # seconds a "+5" score popup stays visible
const POPUP_RISE := 1.6                 # world-units the popup floats upward over its life
const DRAIN_STAMP_DURATION := 1.3       # seconds the "DRAIN" text lingers on a drop
const SPEED_LEVELS := [0.25, 0.5, 1.0, 2.0, 4.0]
const FUNNEL_INDICES := [3, 4]          # convention: walls[3]=left funnel, walls[4]=right

const COL_BG          := Color("0a0a18")
const COL_PLAY_BG     := Color("1a1a2e")
const COL_WALL        := Color.WHITE
const COL_BALL_P1     := Color("4cc9f0")
const COL_BALL_P2     := Color("9d4edd")
const COL_FLIPPER     := Color("f72585")
const COL_BUMPER      := Color("ffd60a")
const COL_BUMPER_HOT  := Color("ffffff")
const COL_DRAIN       := Color(1.0, 0.3, 0.3, 0.6)
const COL_GHOST       := Color(1.0, 1.0, 1.0, 0.18)

var header: Dictionary = {}
var frames: Array = []
var frame_idx: int = 0
var time_acc: float = 0.0
var paused: bool = false
var speed_idx: int = 2  # index into SPEED_LEVELS — default 1.0x

# Per-player per-bumper flash timers (decay from FLASH_DURATION → 0).
var p1_bumper_flash: PackedFloat32Array = PackedFloat32Array()
var p2_bumper_flash: PackedFloat32Array = PackedFloat32Array()

# Floating "+5" / "+3" score popups. Each entry: {pos: Vector2 (world), value: int,
# ttl: float, side: 0|1}. Both lists are merged into `popups` for simpler iteration.
var popups: Array = []

# Drain stamp: shows a large "DRAIN" near the ball when a player drops it.
# Each side has its own ttl + recorded position.
var p1_drain_ttl: float = 0.0
var p1_drain_pos: Vector2 = Vector2.ZERO
var p2_drain_ttl: float = 0.0
var p2_drain_pos: Vector2 = Vector2.ZERO

var play_width: float = 10.0
var play_height: float = 16.0
var ball_radius: float = 0.3
var drain_y: float = 0.0


func _ready() -> void:
	var path: String = _resolve_replay_path()
	if not _load_replay(path):
		push_error("Could not load duel from: %s" % path)
		if _is_headless():
			get_tree().quit(1)
			return

	play_width = float(header.get("play_width", 10.0))
	play_height = float(header.get("play_height", 16.0))
	ball_radius = float(header.get("ball_radius", 0.3))
	drain_y = float(header.get("drain_y", 0.0))

	# Initialise bumper flash trackers.
	var p1_bumpers: Array = header.get("p1", {}).get("bumpers", [])
	var p2_bumpers: Array = header.get("p2", {}).get("bumpers", [])
	p1_bumper_flash.resize(p1_bumpers.size())
	p2_bumper_flash.resize(p2_bumpers.size())
	p1_bumper_flash.fill(0.0)
	p2_bumper_flash.fill(0.0)

	var window_w: int = int(2 * play_width * PIXELS_PER_UNIT + TABLE_GAP + 2 * TABLE_MARGIN.x)
	var window_h: int = int(play_height * PIXELS_PER_UNIT + 2 * TABLE_MARGIN.y)
	if not _is_headless():
		DisplayServer.window_set_size(Vector2i(window_w, window_h))

	var p1m: Dictionary = header.get("p1", {})
	var p2m: Dictionary = header.get("p2", {})
	print("duel loaded: %d frames; p1 walls=%d bumpers=%d  p2 walls=%d bumpers=%d  match=%.1fs" % [
		frames.size(),
		int(p1m.get("walls_rest", []).size()),
		int(p1m.get("bumpers", []).size()),
		int(p2m.get("walls_rest", []).size()),
		int(p2m.get("bumpers", []).size()),
		float(header.get("match_duration", 60.0)),
	])
	if _is_headless():
		get_tree().quit(0)


func _is_headless() -> bool:
	return DisplayServer.get_name() == "headless"


func _resolve_replay_path() -> String:
	var args: PackedStringArray = OS.get_cmdline_user_args()
	for a in args:
		if a.ends_with(".jsonl"):
			return a
	return "res://default_duel.jsonl"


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
			"duel_machine":
				header = data
			"duel_frame":
				frames.append(data)
	file.close()
	return frames.size() > 0


func _decay_flashes(dt: float) -> void:
	for i in range(p1_bumper_flash.size()):
		p1_bumper_flash[i] = max(0.0, p1_bumper_flash[i] - dt)
	for i in range(p2_bumper_flash.size()):
		p2_bumper_flash[i] = max(0.0, p2_bumper_flash[i] - dt)
	p1_drain_ttl = max(0.0, p1_drain_ttl - dt)
	p2_drain_ttl = max(0.0, p2_drain_ttl - dt)
	for p in popups:
		p["ttl"] -= dt
	popups = popups.filter(func(p): return p["ttl"] > 0.0)


func _check_bumper_hit(key: String, prev_idx: int, curr_idx: int,
		flash_array: PackedFloat32Array, side: int) -> void:
	# Detect a transition where the cumulative bumper_hits counter went up;
	# attribute the hit to whichever bumper is closest to the ball, flash
	# that bumper, and spawn a floating score popup over it.
	var prev: Dictionary = frames[prev_idx].get(key, {})
	var curr: Dictionary = frames[curr_idx].get(key, {})
	var prev_hits: int = int(prev.get("bumper_hits", 0))
	var curr_hits: int = int(curr.get("bumper_hits", 0))
	if curr_hits <= prev_hits:
		return
	var ball: Array = curr.get("ball_pos", [0.0, 0.0])
	var bumpers: Array = header.get(key, {}).get("bumpers", [])
	var closest_idx: int = -1
	var min_dist: float = INF
	for i in range(bumpers.size()):
		var bp: Array = bumpers[i].get("pos", [0.0, 0.0])
		var dx: float = float(bp[0]) - float(ball[0])
		var dy: float = float(bp[1]) - float(ball[1])
		var d: float = sqrt(dx * dx + dy * dy)
		if d < min_dist:
			min_dist = d
			closest_idx = i
	if closest_idx >= 0 and closest_idx < flash_array.size():
		flash_array[closest_idx] = FLASH_DURATION
		var b: Dictionary = bumpers[closest_idx]
		var bp_arr: Array = b.get("pos", [0, 0])
		var bp_world := Vector2(bp_arr[0], bp_arr[1])
		var score_val := int(round(float(b.get("score", 5.0))))
		popups.append({
			"pos": bp_world,
			"value": score_val,
			"ttl": POPUP_DURATION,
			"side": side,
		})


func _check_drain(key: String, prev_idx: int, curr_idx: int, side: int) -> void:
	var prev_done: bool = bool(frames[prev_idx].get(key, {}).get("done", false))
	var curr_done: bool = bool(frames[curr_idx].get(key, {}).get("done", false))
	if curr_done and not prev_done:
		var ball: Array = frames[curr_idx].get(key, {}).get("ball_pos", [0.0, 0.0])
		var pos := Vector2(ball[0], ball[1])
		if side == 0:
			p1_drain_ttl = DRAIN_STAMP_DURATION
			p1_drain_pos = pos
		else:
			p2_drain_ttl = DRAIN_STAMP_DURATION
			p2_drain_pos = pos


func _process(delta: float) -> void:
	if frames.is_empty():
		return

	# Flash timers decay in real time, regardless of pause state, so that pausing
	# during a flash lets you see it fade out naturally.
	_decay_flashes(delta)

	if paused:
		return

	var speed_mult: float = SPEED_LEVELS[speed_idx]
	time_acc += delta * speed_mult
	var frame_dt: float = 1.0 / TARGET_FPS
	while time_acc >= frame_dt:
		time_acc -= frame_dt
		var prev: int = frame_idx
		frame_idx = (frame_idx + 1) % frames.size()
		# Detect bumper hits and drains across this frame transition (only when not wrapping).
		if frame_idx > prev:
			_check_bumper_hit("p1", prev, frame_idx, p1_bumper_flash, 0)
			_check_bumper_hit("p2", prev, frame_idx, p2_bumper_flash, 1)
			_check_drain("p1", prev, frame_idx, 0)
			_check_drain("p2", prev, frame_idx, 1)
		else:
			# Wrapped to start — clear any leftover flashes / popups / stamps.
			p1_bumper_flash.fill(0.0)
			p2_bumper_flash.fill(0.0)
			popups.clear()
			p1_drain_ttl = 0.0
			p2_drain_ttl = 0.0
	queue_redraw()


func _input(event: InputEvent) -> void:
	if event is InputEventKey and event.pressed and not event.echo:
		match event.keycode:
			KEY_SPACE:
				paused = not paused
				queue_redraw()
			KEY_R:
				frame_idx = 0
				time_acc = 0.0
				paused = false
				p1_bumper_flash.fill(0.0)
				p2_bumper_flash.fill(0.0)
				popups.clear()
				p1_drain_ttl = 0.0
				p2_drain_ttl = 0.0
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
			KEY_M:
				get_tree().change_scene_to_file("res://main.tscn")
			KEY_Q, KEY_ESCAPE:
				get_tree().quit()


func _world_to_screen(p: Vector2, side: int) -> Vector2:
	var x_offset: float = 0.0
	if side == 1:
		x_offset = play_width * PIXELS_PER_UNIT + TABLE_GAP
	return TABLE_MARGIN + Vector2(x_offset, 0) + Vector2(p.x, play_height - p.y) * PIXELS_PER_UNIT


func _draw() -> void:
	var size: Vector2 = get_viewport_rect().size
	draw_rect(Rect2(Vector2.ZERO, size), COL_BG, true)

	if frames.is_empty():
		var font0: Font = ThemeDB.fallback_font
		draw_string(font0, Vector2(20, 40), "no duel loaded",
				HORIZONTAL_ALIGNMENT_LEFT, -1, 16, Color.WHITE)
		return

	var f: Dictionary = frames[frame_idx]
	_render_player(f, "p1", 0, "P1", COL_BALL_P1, p1_bumper_flash)
	_render_player(f, "p2", 1, "P2", COL_BALL_P2, p2_bumper_flash)
	_draw_score_popups()
	_draw_drain_stamps()
	_draw_progress_bar(f, size)
	_draw_center_hud(f)
	_draw_key_hints(size)


func _render_player(frame_data: Dictionary, key: String, side: int, label: String,
		ball_col: Color, flash_array: PackedFloat32Array) -> void:
	var p_machine: Dictionary = header.get(key, {})
	var p_frame: Dictionary = frame_data.get(key, {})
	var spread_arr: Array = frame_data.get("spread", [0.0, 0.0])
	var spread: float = float(spread_arr[side]) if side < spread_arr.size() else 0.0

	# Background
	var top_left: Vector2 = _world_to_screen(Vector2(0, play_height), side)
	var play_size_v: Vector2 = Vector2(play_width, play_height) * PIXELS_PER_UNIT
	draw_rect(Rect2(top_left, play_size_v), COL_PLAY_BG, true)
	draw_rect(Rect2(top_left, play_size_v), Color(1, 1, 1, 0.15), false, 1.0)

	# Funnel ghost — show rest position of walls 3 and 4 with low alpha so the
	# rotation under spread is visible.
	var rest_walls: Array = p_machine.get("walls_rest", [])
	for k in FUNNEL_INDICES:
		if k < rest_walls.size():
			var w: Array = rest_walls[k]
			var p1v_g: Vector2 = _world_to_screen(Vector2(w[0][0], w[0][1]), side)
			var p2v_g: Vector2 = _world_to_screen(Vector2(w[1][0], w[1][1]), side)
			draw_dashed_line(p1v_g, p2v_g, COL_GHOST, 1.0, 4.0)

	# Live walls — per-frame because the funnel walls track flipper pivots.
	var current_walls: Array = p_frame.get("walls", p_machine.get("walls_rest", []))
	for w in current_walls:
		var p1v: Vector2 = _world_to_screen(Vector2(w[0][0], w[0][1]), side)
		var p2v: Vector2 = _world_to_screen(Vector2(w[1][0], w[1][1]), side)
		draw_line(p1v, p2v, COL_WALL, 2.0)

	# Bumpers — colour and size pulse for the duration of the flash.
	var bumpers: Array = p_machine.get("bumpers", [])
	for i in range(bumpers.size()):
		var b: Dictionary = bumpers[i]
		var bp_arr: Array = b.get("pos", [0, 0])
		var center: Vector2 = _world_to_screen(Vector2(bp_arr[0], bp_arr[1]), side)
		var radius_units: float = float(b.get("radius", 0.5))
		var radius_px: float = radius_units * PIXELS_PER_UNIT
		var flash: float = 0.0
		if i < flash_array.size():
			flash = flash_array[i] / FLASH_DURATION
		var pulse: float = 1.0 + flash * 0.35
		var bumper_col: Color = COL_BUMPER.lerp(COL_BUMPER_HOT, flash * 0.7)
		# Outer glow when flashing.
		if flash > 0.0:
			var glow := Color(COL_BUMPER_HOT.r, COL_BUMPER_HOT.g, COL_BUMPER_HOT.b, 0.5 * flash)
			draw_circle(center, radius_px * (1.4 + flash * 0.4), glow)
		draw_circle(center, radius_px * pulse, bumper_col)
		draw_arc(center, radius_px * pulse, 0.0, TAU, 32, Color.WHITE, 1.0)

	# Drain line
	var drain_a: Vector2 = _world_to_screen(Vector2(0, drain_y), side)
	var drain_b: Vector2 = _world_to_screen(Vector2(play_width, drain_y), side)
	draw_dashed_line(drain_a, drain_b, COL_DRAIN, 1.0, 4.0)

	# Ball trail — fades out behind the ball over TRAIL_LENGTH frames.
	var trail_start: int = max(0, frame_idx - TRAIL_LENGTH + 1)
	for i in range(trail_start, frame_idx):
		var pa_arr: Array = frames[i].get(key, {}).get("ball_pos", [5.0, 14.0])
		var pb_arr: Array = frames[i + 1].get(key, {}).get("ball_pos", [5.0, 14.0])
		var pa: Vector2 = _world_to_screen(Vector2(pa_arr[0], pa_arr[1]), side)
		var pb: Vector2 = _world_to_screen(Vector2(pb_arr[0], pb_arr[1]), side)
		var age: int = frame_idx - i  # age=1 means most recent segment, =TRAIL_LENGTH-1 means oldest
		var t: float = 1.0 - float(age - 1) / float(TRAIL_LENGTH)
		var col := Color(ball_col.r, ball_col.g, ball_col.b, 0.55 * t)
		var thickness: float = max(1.5, ball_radius * PIXELS_PER_UNIT * 1.5 * t)
		draw_line(pa, pb, col, thickness)

	# Ball
	var ball_pos_arr: Array = p_frame.get("ball_pos", [5.0, 14.0])
	var ball_screen: Vector2 = _world_to_screen(Vector2(ball_pos_arr[0], ball_pos_arr[1]), side)
	var ball_r: float = ball_radius * PIXELS_PER_UNIT
	var live_ball_col: Color = ball_col if not bool(p_frame.get("done", false)) else Color(0.4, 0.4, 0.4, 0.7)
	draw_circle(ball_screen, ball_r, live_ball_col)
	draw_arc(ball_screen, ball_r, 0.0, TAU, 24, Color.WHITE, 1.0)

	# Flippers — pivot moves per-frame as opponent applies pressure.
	var pivots: Array = p_frame.get("flipper_pivot", p_machine.get("flipper_pivot_rest", [[0, 0], [0, 0]]))
	var rest_pivots: Array = p_machine.get("flipper_pivot_rest", pivots)
	var lengths: Array = p_machine.get("flipper_length", [1.0, 1.0])
	var angles: Array = p_frame.get("flipper_angle", [0.0, 0.0])
	var actions: Array = p_frame.get("action", [false, false])
	var base_flipper_color: Color = COL_FLIPPER.lerp(Color("ff3333"), spread)
	for k in range(2):
		var pivot: Vector2 = Vector2(pivots[k][0], pivots[k][1])
		var length_v: float = float(lengths[k])
		var angle: float = float(angles[k])
		var pressed: bool = bool(actions[k]) if k < actions.size() else false
		var tip: Vector2 = pivot + Vector2(cos(angle), sin(angle)) * length_v
		var screen_pivot: Vector2 = _world_to_screen(pivot, side)
		var screen_tip: Vector2 = _world_to_screen(tip, side)
		if pressed:
			# Soft yellow halo on the line + a brighter highlight ring at the pivot.
			var glow_col := Color("ffd60a")
			draw_line(screen_pivot, screen_tip, Color(glow_col.r, glow_col.g, glow_col.b, 0.4), 11.0)
			draw_circle(screen_pivot, 7.0, Color(glow_col.r, glow_col.g, glow_col.b, 0.35))
		var fc: Color = base_flipper_color.lerp(Color("ffd60a"), 0.35) if pressed else base_flipper_color
		draw_line(screen_pivot, screen_tip, fc, 5.0)
		draw_circle(screen_pivot, 3.0, fc)
		# Ghost rest pivot when the flipper has been shifted away.
		if spread > 0.05 and k < rest_pivots.size():
			var rest_pivot: Vector2 = Vector2(rest_pivots[k][0], rest_pivots[k][1])
			draw_circle(_world_to_screen(rest_pivot, side), 3.0, Color(1, 1, 1, 0.25))

	# HUD
	var font: Font = ThemeDB.fallback_font
	var match_scores: Array = frame_data.get("match_scores", [0.0, 0.0])
	var match_score: float = float(match_scores[side]) if side < match_scores.size() else 0.0
	var drops: int = int(p_frame.get("drops", 0))
	var policy: String = String(p_machine.get("policy", ""))
	var bumper_hits: int = int(p_frame.get("bumper_hits", 0))

	var top: Vector2 = top_left + Vector2(4, -32)
	var label_text: String = "%s %s  score %+.1f  hits %d  drops %d" % [
		label, ("(" + policy + ")") if policy != "" else "", match_score,
		bumper_hits, drops,
	]
	draw_string(font, top, label_text, HORIZONTAL_ALIGNMENT_LEFT, -1, 14,
			ball_col)

	var ind_pos: Vector2 = top_left + Vector2(4, -10)
	if spread > 0.001:
		var spread_color: Color = Color("ff8800") if spread < 0.7 else Color("ff3333")
		draw_string(font, ind_pos, "OPPONENT PRESSURE: %.1f%%" % (spread * 100.0),
				HORIZONTAL_ALIGNMENT_LEFT, -1, 12, spread_color)
	else:
		draw_string(font, ind_pos, "OPPONENT PRESSURE: 0.0%",
				HORIZONTAL_ALIGNMENT_LEFT, -1, 12, Color(1, 1, 1, 0.5))


func _draw_score_popups() -> void:
	var font: Font = ThemeDB.fallback_font
	for p in popups:
		var ttl: float = float(p["ttl"])
		var t: float = 1.0 - clampf(ttl / POPUP_DURATION, 0.0, 1.0)  # 0 → 1 over life
		var rise: float = POPUP_RISE * t
		var alpha: float = clampf(1.2 - t, 0.0, 1.0)  # plateau then fade
		var world_pos: Vector2 = p["pos"] + Vector2(0.0, rise)
		var side: int = int(p["side"])
		var screen_pos: Vector2 = _world_to_screen(world_pos, side)
		var col := Color("ffe066")
		col.a = alpha
		var text: String = "+%d" % int(p["value"])
		# Drop a shadow for legibility on the bumper colour.
		var shadow := Color(0.0, 0.0, 0.0, alpha * 0.7)
		draw_string(font, screen_pos + Vector2(-12, -2), text,
				HORIZONTAL_ALIGNMENT_CENTER, 24, 18, shadow)
		draw_string(font, screen_pos + Vector2(-12, -3), text,
				HORIZONTAL_ALIGNMENT_CENTER, 24, 18, col)


func _draw_drain_stamps() -> void:
	var font: Font = ThemeDB.fallback_font
	for side_data in [[0, p1_drain_ttl, p1_drain_pos], [1, p2_drain_ttl, p2_drain_pos]]:
		var side: int = side_data[0]
		var ttl: float = side_data[1]
		var pos: Vector2 = side_data[2]
		if ttl <= 0.0:
			continue
		var t: float = 1.0 - clampf(ttl / DRAIN_STAMP_DURATION, 0.0, 1.0)
		var alpha: float = clampf(1.2 - t, 0.0, 1.0)
		var col := Color("ff3344")
		col.a = alpha
		var screen_pos: Vector2 = _world_to_screen(pos + Vector2(0, 0.5 + t * 1.5), side)
		var text := "DRAIN!"
		# Big bold-ish stamp with shadow.
		draw_string(font, screen_pos + Vector2(-30, 1), text,
				HORIZONTAL_ALIGNMENT_CENTER, 60, 24, Color(0.0, 0.0, 0.0, alpha * 0.7))
		draw_string(font, screen_pos + Vector2(-30, 0), text,
				HORIZONTAL_ALIGNMENT_CENTER, 60, 24, col)


func _draw_key_hints(size: Vector2) -> void:
	var font: Font = ThemeDB.fallback_font
	var hint := "SPACE pause   ,/.  speed/step   R restart   M replay viewer   Q quit"
	draw_string(font, Vector2(TABLE_MARGIN.x, size.y - 8.0),
			hint, HORIZONTAL_ALIGNMENT_LEFT, -1, 11, Color(1, 1, 1, 0.45))


func _draw_progress_bar(f: Dictionary, size: Vector2) -> void:
	var bar_x: float = TABLE_MARGIN.x
	var bar_w: float = size.x - 2.0 * TABLE_MARGIN.x
	var bar_y: float = TABLE_MARGIN.y - 22.0
	var bar_h: float = 4.0
	# Track
	draw_rect(Rect2(bar_x, bar_y, bar_w, bar_h), Color(1, 1, 1, 0.12), true)
	# Replay progress (where we are in the recording).
	var replay_t: float = float(frame_idx + 1) / float(frames.size())
	draw_rect(Rect2(bar_x, bar_y, bar_w * replay_t, bar_h), Color(0.4, 0.7, 1.0, 0.65), true)
	# Tick at the match-end point if the match ended early (drained).
	var elapsed: float = float(f.get("elapsed", 0.0))
	var match_duration: float = float(header.get("match_duration", 60.0))
	if frames.size() > 0:
		var last: Dictionary = frames[frames.size() - 1]
		var last_elapsed: float = float(last.get("elapsed", elapsed))
		var end_t: float = clamp(last_elapsed / match_duration, 0.0, 1.0)
		# If match ended before duration, show tick where it ended.
		if end_t < 0.99:
			draw_line(
				Vector2(bar_x + bar_w * end_t, bar_y - 2.0),
				Vector2(bar_x + bar_w * end_t, bar_y + bar_h + 2.0),
				Color("ff3333"), 1.0,
			)


func _draw_center_hud(f: Dictionary) -> void:
	var font: Font = ThemeDB.fallback_font
	var center_x: float = TABLE_MARGIN.x + play_width * PIXELS_PER_UNIT + TABLE_GAP * 0.5
	var elapsed: float = float(f.get("elapsed", 0.0))
	var match_duration: float = float(header.get("match_duration", 60.0))
	var time_left: float = max(0.0, match_duration - elapsed)

	draw_string(font, Vector2(center_x - 40, TABLE_MARGIN.y - 50),
			"%.1fs" % time_left, HORIZONTAL_ALIGNMENT_CENTER, 80, 18, Color.WHITE)

	# Speed indicator (only when not at 1x or paused).
	var speed_mult: float = SPEED_LEVELS[speed_idx]
	if paused:
		draw_string(font, Vector2(center_x - 40, TABLE_MARGIN.y - 28),
				"PAUSED", HORIZONTAL_ALIGNMENT_CENTER, 80, 11, Color("ffaa33"))
	elif speed_mult != 1.0:
		draw_string(font, Vector2(center_x - 40, TABLE_MARGIN.y - 28),
				"%.2fx" % speed_mult, HORIZONTAL_ALIGNMENT_CENTER, 80, 11, Color(1, 1, 1, 0.65))

	# End-of-match summary on the final frame.
	if frame_idx == frames.size() - 1:
		var match_scores: Array = f.get("match_scores", [0.0, 0.0])
		var s1: float = float(match_scores[0])
		var s2: float = float(match_scores[1])
		var p1_done: bool = bool(f.get("p1", {}).get("done", false))
		var p2_done: bool = bool(f.get("p2", {}).get("done", false))
		var winner_text: String = "TIE"
		var winner_color: Color = Color.WHITE
		var subtitle: String = ""
		if p1_done and p2_done:
			winner_text = "TIE"
			subtitle = "both balls drained"
		elif p1_done:
			winner_text = "P2 WINS"
			winner_color = COL_BALL_P2
			subtitle = "P1 dropped the ball"
		elif p2_done:
			winner_text = "P1 WINS"
			winner_color = COL_BALL_P1
			subtitle = "P2 dropped the ball"
		else:
			if s1 > s2:
				winner_text = "P1 WINS"
				winner_color = COL_BALL_P1
				subtitle = "on score after full match"
			elif s2 > s1:
				winner_text = "P2 WINS"
				winner_color = COL_BALL_P2
				subtitle = "on score after full match"
			else:
				winner_text = "TIE"
				subtitle = "scores equal after full match"
		draw_string(font, Vector2(center_x - 80, TABLE_MARGIN.y + 30),
				winner_text, HORIZONTAL_ALIGNMENT_CENTER, 160, 22, winner_color)
		draw_string(font, Vector2(center_x - 80, TABLE_MARGIN.y + 50),
				subtitle, HORIZONTAL_ALIGNMENT_CENTER, 160, 11, Color(1, 1, 1, 0.7))
		draw_string(font, Vector2(center_x - 80, TABLE_MARGIN.y + 70),
				"P1 %+.1f   P2 %+.1f" % [s1, s2],
				HORIZONTAL_ALIGNMENT_CENTER, 160, 14, Color.WHITE)
		draw_string(font, Vector2(center_x - 80, TABLE_MARGIN.y + 100),
				"R restart   M replay viewer",
				HORIZONTAL_ALIGNMENT_CENTER, 160, 12, Color.WHITE)
