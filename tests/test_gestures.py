import pytest

from toneswiper import gestures, todi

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


def label(points, double=False, held=False, modifiers=()):
    return todi.transcribe(gestures.gesture_symbols(points, H, double, held) + list(modifiers))


@pytest.mark.parametrize('points, double, held, expected', [
    ([(500, HIGH)], False, False, 'H*'),
    ([(500, LOW)], False, False, 'L*'),
    ([(500, HIGH)], False, True, 'H*'),  # holding without moving: still a click
    (path(LOW, HIGH), False, False, 'L*H'),
    (path(HIGH, LOW), False, False, 'H*L'),
    (path(LOW, HIGH, LOW), False, False, 'L*HL'),
    (path(HIGH, LOW, HIGH), False, False, 'H*LH'),
    (path(HIGH, HIGH + 25), False, True, 'H*!H'),  # click high, hold, drag down a bit
    (path(HIGH, LOW), False, True, 'H*L'),  # hold, then drag down a lot: just a fall
    (path(MID + 10, LOW), False, True, 'H*L'),  # chant only from the upper half
    ([(500, HIGH)], True, False, 'H%'),
    ([(500, LOW)], True, False, 'L%'),
    (path(LOW, HIGH), True, False, 'H%'),
    (path(HIGH, LOW), True, False, 'L%'),
    (path(HIGH, LOW, HIGH), True, False, 'H*L H%'),
    (path(MID, MID, dx=10), True, False, '%'),  # double-click and drag right
    ([(500, MID)], True, True, '%'),
    ([(500, HIGH)], True, True, '%H'),
    ([(500, LOW)], True, True, '%L'),
])
def test_gestures(points, double, held, expected):
    assert label(points, double, held) == expected


@pytest.mark.parametrize('points, double, held', [
    (path(HIGH, LOW, HIGH, LOW), False, False),  # no more than two turns
    (path(LOW, HIGH, LOW), True, False),  # no combining of double-click with other drags
    (path(HIGH, LOW), True, True),  # no %HL
    (path(MID, MID, dx=10), True, True),
])
def test_not_gestures(points, double, held):
    assert gestures.gesture_symbols(points, H, double, held) is None


def test_modifiers():
    assert label(path(HIGH, LOW), modifiers='!') == '!H*L'
    assert label([(500, LOW)], modifiers='?') == 'L*?'


def test_small_movements_are_ignored():
    jitter = [(500 + i, HIGH + (-1) ** i * 0.04 * H) for i in range(20)]  # wobbling by < 10% of the height
    assert label(jitter) == 'H*'


def test_direction_changes_need_threshold():
    assert gestures.vertical_directions([100, 60, 70, 20], threshold=20) == ['up']  # small dip ignored
    assert gestures.vertical_directions([100, 60, 85, 20], threshold=20) == ['up', 'down', 'up']
    assert gestures.vertical_directions([100, 110, 90], threshold=20) == []
