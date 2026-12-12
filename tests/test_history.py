from toneswiper.history import History


def test_undo_redo():
    h = History('a')
    assert h.undo() is None and h.redo() is None
    assert h.record('b') and h.record('c')
    assert not h.record('c')  # unchanged: nothing recorded
    assert h.undo() == 'b' and h.undo() == 'a' and h.undo() is None
    assert h.redo() == 'b' and h.current == 'b'


def test_recording_after_undo_drops_redo():
    h = History('a')
    h.record('b')
    h.record('c')
    h.undo()
    h.record('d')
    assert h.redo() is None
    assert h.undo() == 'b' and h.undo() == 'a'


def test_limited_size():
    h = History(0)
    h.MAX_STATES = 3
    for state in range(1, 6):
        h.record(state)
    assert h.states == [3, 4, 5] and h.current == 5
    assert h.undo() == 4 and h.undo() == 3 and h.undo() is None
