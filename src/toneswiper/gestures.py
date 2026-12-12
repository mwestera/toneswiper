"""
Mouse gestures on the spectrogram (left button), as an alternative to the hotkeys. Only these (no combining):

- Click high/low (upper/lower half): H*/L*.
- Drag up/down: L*H/H*L; low-high-low: L*HL; high-low-high: H*LH.
- Click high, hold, then drag down a bit: H*!H (vocative chant).
- Drag right, at high/middle/low height: H%/%/L% (right boundaries).
- Drag left, at high/low height: %H/%L (left boundaries).
- Ctrl for downstep, Shift for uncertain (as with the hotkeys).

Each gesture results in the symbols of the corresponding hotkeys (see todi.py), hence the same labels.
The time of the annotation is where the gesture starts (horizontally), regardless of the playback position.
Free of Qt: points are (x, y) in pixels, y relative to the top of the spectrogram (growing downward).
"""
import statistics

HOLD_MS = 400  # not moving for this long after pressing counts as holding
HOLD_RADIUS_PX = 4  # moving less than this doesn't count as moving (for holding)
MIN_VERTICAL_FRACTION = .1  # of the spectrogram's height: smaller vertical movements don't count as up/down
MIN_HORIZONTAL_PX = 30  # for a horizontal drag (boundaries)
HORIZONTAL_RATIO = 2  # a horizontal drag moves at least this much more horizontally than vertically
ZIGZAG_FRACTION = .05  # of the spectrogram's height: a horizontal drag may not go up and down by more than this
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


def level(ys: list[float], height: float) -> str | None:
    """
    'H' or 'L' if (most of) the path is in the upper or lower third of the spectrogram, None if in the middle.
    """
    y = statistics.median(ys)
    return 'H' if y < height / 3 else 'L' if y > 2 * height / 3 else None


def gesture_symbols(points: list[tuple[float, float]], height: float, held: bool) -> list[str] | None:
    """
    The symbols (as in todi.py, excluding the modifiers '!' and '?') for a gesture, or None if it isn't one.
    points: the path of the pointer; height: of the spectrogram; held: whether the pointer was held still after
    pressing.
    """
    xs, ys = [x for x, _ in points], [y for _, y in points]
    dx = xs[-1] - xs[0]
    if abs(dx) >= MIN_HORIZONTAL_PX and abs(dx) >= HORIZONTAL_RATIO * (max(ys) - min(ys)):  # boundaries
        if len(vertical_directions(ys, ZIGZAG_FRACTION * height)) > 1:  # a squiggle, not a straight(ish) line
            return None
        tone = level(ys, height)
        if dx > 0:
            return [tone, '>'] if tone else ['>']  # H%, L%, %
        return ['<', tone] if tone else None  # %H, %L (no left %)

    path = ''.join(tones(ys, height))
    if held and path == 'HL' and ys[0] < height / 2 and max(ys) - ys[0] < CHANT_MAX_FRACTION * height:
        return ['H', '\\']  # H*!H
    if path in ('H', 'L', 'LH', 'HL', 'LHL', 'HLH'):
        return list(path)
    return None


HELP = [  # for the help text: (gesture, [(variant, symbols)]), the labels coming from the scheme in use
    ('Click', [('high (upper half)', ['H']), ('low (lower half)', ['L'])]),
    ('Drag', [('up', ['L', 'H']), ('down', ['H', 'L']), ('low-high-low', ['L', 'H', 'L']),
              ('high-low-high', ['H', 'L', 'H'])]),
    ('Click high and hold', [('then drag down a bit', ['H', '\\'])]),
    ('Drag right', [('high (upper third)', ['H', '>']), ('middle', ['>']), ('low (lower third)', ['L', '>'])]),
    ('Drag left', [('high', ['<', 'H']), ('low', ['<', 'L'])]),
]


def help_html(transcribe) -> str:
    """
    The help text about gestures, with the labels that the given transcribe function (of the scheme in use) gives;
    gestures without a valid label in that scheme are left out.
    """
    items = []
    for gesture, variants in HELP:
        described = []
        for variant, symbols in variants:
            try:
                described.append(f'{variant}: {transcribe(symbols)}')
            except ValueError:
                continue
        if described:
            items.append(f'<li><b>{gesture}</b> ' + '; '.join(described) + '.')
    return ('<h2>🖱 Mouse gestures on the spectrogram</h2>'
            '<ul>'
            '<li>Annotations are placed where a gesture starts (horizontally).'
            + ''.join(items) +
            '<li>Hold <b>Control</b> or <b>Shift</b> as with the hotkeys (e.g., downstep, uncertain).'
            '</ul>')
