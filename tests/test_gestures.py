import pytest

pytest.importorskip('PyQt6.QtWidgets', exc_type=ImportError)  # (gestures.py also has the Qt input part)

from toneswiper import todi  # noqa: E402
from toneswiper.gui import gestures  # noqa: E402

H = 200  # spectrogram height in px
HIGH, MID, LOW = 40, 100, 160


def path(*ys, x0=500, dx=5):
    """
    Points along the given heights, with intermediate points (as a real mouse path would have).
    """
    points = []
    for y0, y1 in zip(ys, ys[1:]):
        for i in range(10):
            points.append((x0 + dx * len(points), y0 + (y1 - y0) * i / 10))
    points.append((x0 + dx * len(points), ys[-1]))
    return points


def label(points, held=False, modifiers=()):
    return todi.transcribe(gestures.gesture_symbols(points, H, held) + list(modifiers))


def horizontal(y, dx):
    return [(500 + dx * i / 10, y + (-1) ** i * 3) for i in range(11)]  # (with a bit of vertical wobble)


@pytest.mark.parametrize('points, held, expected', [
    ([(500, HIGH)], False, 'H*'),
    ([(500, LOW)], False, 'L*'),
    ([(500, HIGH)], True, 'H*'),  # holding without moving: still a click
    (path(LOW, HIGH), False, 'L*H'),
    (path(HIGH, LOW), False, 'H*L'),
    (path(LOW, HIGH, LOW), False, 'L*HL'),
    (path(HIGH, LOW, HIGH), False, 'H*LH'),
    (path(HIGH, HIGH + 25, dx=1), True, 'H*!H'),  # click high, hold, drag down a bit
    (path(HIGH, LOW), True, 'H*L'),  # hold, then drag down a lot: just a fall
    (path(MID + 10, LOW), True, 'H*L'),  # chant only from the upper half
    # boundaries: horizontal drags
    (horizontal(HIGH, 60), False, 'H%'),
    (horizontal(MID, 60), False, '%'),
    (horizontal(LOW, 60), False, 'L%'),
    (horizontal(HIGH, -60), False, '%H'),
    (horizontal(LOW, -60), False, '%L'),
    (horizontal(HIGH, 60), True, 'H%'),  # holding doesn't matter
])
def test_gestures(points, held, expected):
    assert label(points, held) == expected


@pytest.mark.parametrize('points', [
    path(HIGH, LOW, HIGH, LOW),  # no more than two turns
    horizontal(MID, -60),  # no left %
    horizontal(HIGH, 20),  # too short for a boundary; and no vertical movement either...
])
def test_not_gestures(points):
    symbols = gestures.gesture_symbols(points, H, False)
    assert symbols is None or symbols == ['H']  # (...so it's just a click, H*)


@pytest.mark.parametrize('amplitude', [15, 30])
def test_squiggle_is_not_a_boundary(amplitude):
    squiggle = [(500 + 10 * i, MID + (-1) ** i * amplitude / 2) for i in range(20)]  # rightwards, zigzagging
    assert gestures.gesture_symbols(squiggle, H, False) is None


def test_sloping_boundary_drag():
    assert label([(500 + 10 * i, HIGH - 10 + 2 * i) for i in range(10)]) == 'H%'  # 18 px down over 90 px


@pytest.mark.parametrize('ys', [(HIGH, LOW), (LOW, HIGH), (LOW, HIGH, LOW), (HIGH, LOW, HIGH)])
def test_accent_drags_not_leftward(ys):
    assert gestures.gesture_symbols(path(*ys, dx=-5), H, False) is None  # drawn right-to-left
    assert gestures.gesture_symbols(path(*ys, dx=-.4), H, False) is not None  # straight(ish), < 10 px leftward: fine
    assert gestures.gesture_symbols(path(*ys, dx=5), H, False) is not None


def test_chant_not_leftward():
    assert gestures.gesture_symbols(path(HIGH, HIGH + 25, dx=-2), H, True) is None


def test_diagonal_drag_is_vertical():
    points = [(500 + i * 4, HIGH + i * 10) for i in range(11)]  # 40 px right, 100 px down
    assert label(points) == 'H*L'


def test_modifiers():
    assert label(path(HIGH, LOW), modifiers='!') == '!H*L'
    assert label([(500, LOW)], modifiers='?') == 'L*?'


def test_small_movements_are_ignored():  # (by a click)
    jitter = [(500 + i, HIGH + (-1) ** i * 0.04 * H) for i in range(20)]  # wobbling by < 10% of the height
    assert label(jitter) == 'H*'


def test_direction_changes_need_threshold():
    assert gestures.vertical_directions([100, 60, 70, 20], threshold=20) == ['up']  # small dip ignored
    assert gestures.vertical_directions([100, 60, 85, 20], threshold=20) == ['up', 'down', 'up']
    assert gestures.vertical_directions([100, 110, 90], threshold=20) == []


def test_help_with_todi():
    text = gestures.help_html(todi.transcribe)
    for label in ['H*', 'L*', 'L*H', 'H*L', 'L*HL', 'H*LH', 'H*!H', '%H', '%L', 'H%', 'L%', 'middle: %;']:
        assert label in text, label


def test_help_with_other_scheme():
    def transcribe(symbols):
        if '<' in symbols:
            raise ValueError('no left boundaries in this scheme')
        return '-'.join(symbols)
    text = gestures.help_html(transcribe)
    assert 'high (upper half): H;' in text and 'H->' in text and 'middle: >;' in text
    assert 'Drag left' not in text  # nothing valid left
    assert 'H*' not in text


def test_help_matches_gestures():
    """
    Each gesture in the help has the shape listed there; every shape is in the help.
    """
    examples = {
        ('Click', 'high (upper half)'): ([(500, HIGH)], False),
        ('Click', 'low (lower half)'): ([(500, LOW)], False),
        ('Drag (not leftward)', 'up'): (path(MID + 40, HIGH), False),
        ('Drag (not leftward)', 'down'): (path(MID - 40, LOW), False),
        ('Drag (not leftward)', 'low-high-low'): (path(LOW, HIGH, LOW), False),
        ('Drag (not leftward)', 'high-low-high'): (path(HIGH, LOW, HIGH), False),
        ('Click high and hold', 'then drag down a bit'): (path(HIGH, HIGH + 25, dx=1), True),
        ('Drag right', 'high (upper third)'): (horizontal(HIGH, 60), False),
        ('Drag right', 'middle'): (horizontal(MID, 60), False),
        ('Drag right', 'low (lower third)'): (horizontal(LOW, 60), False),
        ('Drag left', 'high'): (horizontal(HIGH, -60), False),
        ('Drag left', 'middle'): (horizontal(MID, -60), False),
        ('Drag left', 'low'): (horizontal(LOW, -60), False),
    }
    shapes = []
    for gesture, variants in gestures.HELP:
        for variant, shape in variants:
            points, held = examples[gesture, variant]
            assert gestures.gesture_shape(points, H, held) == shape, (gesture, variant)
            shapes.append(shape)
    assert sorted(shapes) == sorted(gestures.SHAPES)


def test_todi_table_covers_known_shapes():
    assert set(todi.GESTURE_SYMBOLS) <= set(gestures.SHAPES)
    assert set(gestures.SHAPES) - set(todi.GESTURE_SYMBOLS) == {'drag_left_middle'}  # (no left %)


def test_other_table():
    table = {'click_high': ['H'], 'drag_right_middle': ['H', '>']}  # e.g., another scheme's
    assert gestures.gesture_symbols([(500, HIGH)], H, False, table) == ['H']
    assert gestures.gesture_symbols(horizontal(MID, 60), H, False, table) == ['H', '>']
    assert gestures.gesture_symbols([(500, LOW)], H, False, table) is None  # not one of its gestures
    text = gestures.help_html(lambda symbols: '+'.join(symbols), table)
    assert 'high (upper half): H;' not in text and 'high (upper half): H.' in text and 'middle: H+>' in text
    assert 'Drag left' not in text


def test_scheme_without_gesture_table_gets_todis(tmp_path):
    from toneswiper import scheme
    source = open(todi.__file__).read()
    start = source.index('GESTURE_SYMBOLS = {')
    end = source.index('}\n', start) + 2
    path = tmp_path / 'no_gestures.py'
    path.write_text(source[:start] + source[end:])
    try:
        scheme.load(str(path))
        assert not hasattr(scheme.current, 'GESTURE_SYMBOLS')
        assert gestures.symbol_table() is todi.GESTURE_SYMBOLS
        assert label(horizontal(HIGH, 60)) == 'H%'
    finally:
        scheme.reset()
