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


def label(points, double=False, held=False, button='left', modifiers=()):
    return todi.transcribe(gestures.gesture_symbols(points, H, double, held, button) + list(modifiers))


@pytest.mark.parametrize('points, button, double, held, expected', [
    ([(500, HIGH)], 'left', False, False, 'H*'),
    ([(500, LOW)], 'left', False, False, 'L*'),
    ([(500, HIGH)], 'left', False, True, 'H*'),  # holding without moving: still a click
    (path(LOW, HIGH), 'left', False, False, 'L*H'),
    (path(HIGH, LOW), 'left', False, False, 'H*L'),
    (path(LOW, HIGH, LOW), 'left', False, False, 'L*HL'),
    (path(HIGH, LOW, HIGH), 'left', False, False, 'H*LH'),
    (path(HIGH, HIGH + 25), 'left', False, True, 'H*!H'),  # click high, hold, drag down a bit
    (path(HIGH, LOW), 'left', False, True, 'H*L'),  # hold, then drag down a lot: just a fall
    (path(MID + 10, LOW), 'left', False, True, 'H*L'),  # chant only from the upper half
    # left boundaries: double left click
    ([(500, HIGH)], 'left', True, False, '%H'),
    ([(500, HIGH)], 'left', True, True, '%H'),  # holding allowed
    (path(MID, LOW), 'left', True, False, '%H'),  # drag down
    ([(500, LOW)], 'left', True, False, '%L'),
    (path(MID, HIGH), 'left', True, False, '%L'),  # drag up
    # right boundaries: double right click
    ([(500, HIGH)], 'right', True, False, 'H%'),
    ([(500, HIGH)], 'right', True, True, 'H%'),  # holding allowed
    (path(MID, HIGH), 'right', True, False, 'H%'),  # drag up
    ([(500, LOW)], 'right', True, False, 'L%'),
    (path(MID, LOW), 'right', True, False, 'L%'),  # drag down
    (path(HIGH, LOW, HIGH), 'right', True, False, 'H*L H%'),
    (path(MID, MID, dx=10), 'right', True, False, '%'),  # drag right
    ([(500, MID)], 'right', True, True, '%'),  # hold in the middle
    # ... and the same with a single right click:
    ([(500, HIGH)], 'right', False, False, 'H%'),
    (path(MID, LOW), 'right', False, False, 'L%'),
    (path(HIGH, LOW, HIGH), 'right', False, False, 'H*L H%'),
    (path(MID, MID, dx=10), 'right', False, False, '%'),
    ([(500, MID)], 'right', False, True, '%'),
])
def test_gestures(points, button, double, held, expected):
    assert label(points, double, held, button) == expected


@pytest.mark.parametrize('points, button, double, held', [
    (path(HIGH, LOW, HIGH, LOW), 'left', False, False),  # no more than two turns
    (path(MID, MID, dx=10), 'left', True, False),  # no left %
    (path(HIGH, LOW, HIGH), 'left', True, False),
    (path(LOW, HIGH, LOW), 'right', True, False),
])
def test_not_gestures(points, button, double, held):
    assert gestures.gesture_symbols(points, H, double, held, button) is None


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
