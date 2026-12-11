"""
Mouse gestures on the spectrogram, as an alternative to the hotkeys. Only these (no combining, as with hotkeys):

- Click high/low (upper/lower half): H*/L*.
- Drag up/down: L*H/H*L; low-high-low: L*HL; high-low-high: H*LH.
- Click high, hold, then drag down a bit: H*!H (vocative chant).
- Double-click high/low, or double-click and drag up/down: H%/L%.
- Double-click and drag high-low-high: H*L H%.
- Double-click and drag right (horizontally), or double-click and hold in the middle: %.
- Double-click and hold high/low: %H/%L.
- Ctrl for downstep, Shift for uncertain (as with the hotkeys).

Each gesture results in the symbols of the corresponding hotkeys (see todi.py), hence the same labels.
The time of the annotation is where the gesture starts (horizontally), regardless of the playback position.
Free of Qt: points are (x, y) in pixels, y relative to the top of the spectrogram (growing downward).
"""

HOLD_MS = 400  # not moving for this long after pressing counts as holding
HOLD_RADIUS_PX = 4  # moving less than this doesn't count as moving (for holding)
MIN_VERTICAL_FRACTION = .1  # of the spectrogram's height: smaller vertical movements don't count as up/down
MIN_HORIZONTAL_PX = 30  # for a horizontal drag (double-click and drag right)
CHANT_MAX_FRACTION = .3  # of the spectrogram's height: holding then dragging down further is just H*L


def vertical_directions(ys: list[float], threshold: float) -> list[str]:
    """
    The sequence of vertical directions ('up', 'down') of a path, ignoring movements smaller than threshold.
    """
    directions = []
    extreme = ys[0]  # the start, or the furthest point reached in the current direction
    for y in ys[1:]:
        current = directions[-1] if directions else None
        if current == 'up' and y < extreme or current == 'down' and y > extreme:
            extreme = y  # further in the same direction
        elif current != 'up' and y <= extreme - threshold:
            directions.append('up')
            extreme = y
        elif current != 'down' and y >= extreme + threshold:
            directions.append('down')
            extreme = y
    return directions


def height_tone(y: float, height: float) -> str:
    return 'H' if y < height / 2 else 'L'


def tones(ys: list[float], height: float) -> list[str]:
    """
    Tone symbols of a path: a single tone by height if it doesn't move (much) vertically, otherwise a tone at
    the start and one after each (change of) direction.
    """
    directions = vertical_directions(ys, MIN_VERTICAL_FRACTION * height)
    if not directions:
        return [height_tone(ys[0], height)]
    return ['L' if directions[0] == 'up' else 'H'] + ['H' if d == 'up' else 'L' for d in directions]


def gesture_symbols(points: list[tuple[float, float]], height: float, double: bool, held: bool) -> list[str] | None:
    """
    The symbols (as in todi.py, excluding the modifiers '!' and '?') for a gesture, or None if it isn't one.
    points: the path of the pointer; height: of the spectrogram; double: whether it began with a double-click;
    held: whether the pointer was held still after pressing.
    """
    xs, ys = [x for x, _ in points], [y for _, y in points]
    path = ''.join(tones(ys, height))
    moved = len(path) > 1
    horizontal = not moved and xs[-1] - xs[0] >= MIN_HORIZONTAL_PX
    middle = height / 3 <= ys[0] <= 2 * height / 3

    if not double:
        if held and path == 'HL' and ys[0] < height / 2 and max(ys) - ys[0] < CHANT_MAX_FRACTION * height:
            return ['H', '\\']  # H*!H
        if path in ('H', 'L', 'LH', 'HL', 'LHL', 'HLH'):
            return list(path)
        return None
    if held:
        if moved or horizontal:
            return None
        return ['>'] if middle else ['<', path]  # %, %H, %L
    if horizontal:
        return ['>']  # %
    if path in ('H', 'L', 'LH', 'HL'):
        return [path[-1], '>']  # H%, L%
    if path == 'HLH':
        return ['H', 'L', 'H', '>']  # H*L H%
    return None


HELP_HTML = ("<h2>🖱 Mouse gestures on the spectrogram</h2>"
             "<ul>"
             "<li>Annotations are placed where a gesture starts (horizontally)."
             "<li><b>Click</b> high/low (upper/lower half): H*/L*."
             "<li><b>Drag</b> up/down: L*H/H*L; low-high-low: L*HL; high-low-high: H*LH."
             "<li><b>Click high and hold</b>, then drag down a bit: H*!H."
             "<li><b>Double-click</b> high/low, or double-click and drag up/down: H%/L%; "
             "double-click and drag high-low-high: H*L H%; double-click and drag right: %."
             "<li><b>Double-click and hold</b> high/low: %H/%L; in the middle: %."
             "<li>Hold <b>Control</b> for downstep, <b>Shift</b> for uncertain."
             "</ul>")
