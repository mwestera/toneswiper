"""
Smoke tests of the main window, simulating key presses (needs pytest-qt and a display, or QT_QPA_PLATFORM=offscreen).
"""
import json
import logging

import pytest

pytest.importorskip('pytestqt')
try:
    from types import SimpleNamespace
    from PyQt6.QtCore import Qt, QSettings, QEvent, QPointF
    from PyQt6.QtGui import QMouseEvent
    from toneswiper import window, events, panel as panel_module
except ImportError:  # no Qt
    pytest.skip('needs PyQt6', allow_module_level=True)


@pytest.fixture
def make_window(qtbot, fake_audio_stream, monkeypatch, make_audio, tmp_path):
    settings_path = str(tmp_path / 'settings.ini')  # don't touch the user's real settings
    monkeypatch.setattr(window, 'QSettings', lambda *args: QSettings(settings_path, QSettings.Format.IniFormat))

    def make(**kwargs):
        files = [make_audio('a.wav', seconds=2), make_audio('b.wav', seconds=1)]
        w = window.ToneSwiperWindow(files, **kwargs)
        qtbot.addWidget(w)
        w.audioplayer.pause()
        return w
    return make


@pytest.fixture
def event_log(tmp_path):
    log_dir = tmp_path / 'measurements'
    events.setup(enabled=True, arguments={}, log_dir=str(log_dir))
    yield lambda: [json.loads(line.split('] ', 1)[1]) for line in next(log_dir.iterdir()).read_text().splitlines()]
    logger = logging.getLogger('measurer')
    for handler in list(logger.handlers):
        handler.close()
        logger.removeHandler(handler)
    logger.setLevel(logging.CRITICAL + 1)


def press_together(qtbot, w, *keys):
    for key in keys:
        qtbot.keyPress(w, key)
    for key in keys:
        qtbot.keyRelease(w, key)


def annotations(w):
    return sorted((round(b.relative_x * w.audioplayer.duration_ms), b.toPlainText())
                  for b in w.transcription_panel.get_annotations())


def test_hotkey_annotation_autosave_and_events(make_window, qtbot, tmp_path, event_log):
    json_path = tmp_path / 'out.json'
    w = make_window(save_as_json=str(json_path))
    player = w.audioplayer
    player.set_position(player.sample_rate)  # 1 s; annotation goes at the delayed ('ghost') position
    expected_ms = 1000 - player.frame_to_original_ms(player.actual_ghost_delay)

    press_together(qtbot, w, Qt.Key.Key_Up, Qt.Key.Key_Down)
    [(position, label)] = annotations(w)
    assert label == 'H*L' and position == pytest.approx(expected_ms, abs=10)

    qtbot.keyClick(w, Qt.Key.Key_PageDown)  # next file: autosaves
    saved = json.loads(json_path.read_text())
    assert [label for _, label in saved[w.wavfiles[0]]] == ['H*L'] and saved[w.wavfiles[1]] == []

    actions = [row['action'] for row in event_log()]
    assert actions[:4] == ['start', 'load_sound', 'add_annotation', 'load_sound']


def test_modifiers_and_undo(make_window, qtbot):
    w = make_window()
    w.audioplayer.set_position(w.audioplayer.sample_rate)
    press_together(qtbot, w, Qt.Key.Key_Control, Qt.Key.Key_Up)
    press_together(qtbot, w, Qt.Key.Key_Shift, Qt.Key.Key_Down)
    assert sorted(label for _, label in annotations(w)) == ['!H*', 'L*?']
    qtbot.keyClick(w, Qt.Key.Key_Z, Qt.KeyboardModifier.ControlModifier)  # removes the most recent one
    assert [label for _, label in annotations(w)] == ['!H*']


def test_fall_rise_with_keys(make_window, qtbot):
    w = make_window()
    w.audioplayer.set_position(w.audioplayer.sample_rate)
    qtbot.keyPress(w, Qt.Key.Key_Up)
    qtbot.keyPress(w, Qt.Key.Key_Down)
    qtbot.keyRelease(w, Qt.Key.Key_Up)
    qtbot.keyPress(w, Qt.Key.Key_Up)
    qtbot.keyPress(w, Qt.Key.Key_Right)
    for key in (Qt.Key.Key_Down, Qt.Key.Key_Up, Qt.Key.Key_Right):
        qtbot.keyRelease(w, key)
    assert [label for _, label in annotations(w)] == ['H*L', 'H%']  # i.e., H*L H% (split into two bubbles)


def test_invalid_sequence_adds_nothing(make_window, qtbot):
    w = make_window()
    press_together(qtbot, w, Qt.Key.Key_Left, Qt.Key.Key_Right)
    assert annotations(w) == []


def test_split_label_and_save_on_close(make_window, qtbot, tmp_path):
    json_path = tmp_path / 'out.json'
    w = make_window(save_as_json=str(json_path))
    w.audioplayer.set_position(w.audioplayer.sample_rate)
    press_together(qtbot, w, Qt.Key.Key_Up, Qt.Key.Key_Down, Qt.Key.Key_Right)  # H*L L%: two bubbles
    assert [label for _, label in annotations(w)] == ['H*L', 'L%']
    w.close()
    saved = json.loads(json_path.read_text())
    assert sorted(label for _, label in saved[w.wavfiles[0]]) == ['H*L', 'L%']


def test_playback_settings_are_remembered(make_window, qtbot):
    w = make_window()
    qtbot.keyClick(w, Qt.Key.Key_Minus)
    assert w.audioplayer.PLAYBACK_RATE == pytest.approx(0.9)
    w.close()
    w2 = make_window()
    assert w2.audioplayer.PLAYBACK_RATE == pytest.approx(0.9)
    w2.reset_settings()
    assert w2.audioplayer.PLAYBACK_RATE == 1


def test_autosave_writes_only_changes(make_window, qtbot, tmp_path):
    json_path = tmp_path / 'out.json'
    w = make_window(save_as_json=str(json_path))
    w.autosave()
    assert not json_path.exists()  # nothing changed yet
    w.audioplayer.set_position(w.audioplayer.sample_rate)
    press_together(qtbot, w, Qt.Key.Key_Up)
    w.autosave()
    assert [label for _, label in json.loads(json_path.read_text())[w.wavfiles[0]]] == ['H*']


class Mouse:
    """
    Sends mouse events (in scene coordinates) straight to the panel's handlers, with a fake clock (for holding).
    """
    HIGH, LOW, MID = 40, 160, 100  # heights within the spectrogram (0-200)

    def __init__(self, panel, monkeypatch):
        self.panel = panel
        self.now = 100.0
        monkeypatch.setattr(panel_module, 'time', SimpleNamespace(monotonic=lambda: self.now))
        self.x = panel.mapToScene(panel.viewport().rect().center()).x()  # somewhere in view

    def event(self, kind, y, dx=0, modifiers=Qt.KeyboardModifier.NoModifier):
        pos = QPointF(self.panel.mapFromScene(QPointF(self.x + dx, y)))
        left, none = Qt.MouseButton.LeftButton, Qt.MouseButton.NoButton
        button = none if kind == QEvent.Type.MouseMove else left
        buttons = none if kind == QEvent.Type.MouseButtonRelease else left
        return QMouseEvent(kind, pos, self.panel.viewport().mapToGlobal(pos), button, buttons, modifiers)

    def gesture(self, *ys, double=False, hold=False, modifiers=Qt.KeyboardModifier.NoModifier):
        if double:  # first click of the double-click
            self.panel.mousePressEvent(self.event(QEvent.Type.MouseButtonPress, ys[0]))
            self.panel.mouseReleaseEvent(self.event(QEvent.Type.MouseButtonRelease, ys[0]))
            self.now += .1
        press = self.panel.mouseDoubleClickEvent if double else self.panel.mousePressEvent
        press(self.event(QEvent.Type.MouseButtonDblClick if double else QEvent.Type.MouseButtonPress, ys[0]))
        if hold:
            self.now += .5
        for y0, y1 in zip(ys, ys[1:]):
            for i in range(1, 11):
                self.now += .01
                self.panel.mouseMoveEvent(self.event(QEvent.Type.MouseMove, y0 + (y1 - y0) * i / 10, dx=i))
        self.panel.mouseReleaseEvent(self.event(QEvent.Type.MouseButtonRelease, ys[-1], modifiers=modifiers))
        self.panel.commit_pending_click()  # instead of waiting for the double-click interval


@pytest.fixture
def mouse_window(make_window, monkeypatch):
    w = make_window()
    w.show()
    return w, Mouse(w.transcription_panel, monkeypatch)


@pytest.mark.parametrize('ys, double, hold, expected', [
    ([Mouse.HIGH], False, False, 'H*'),
    ([Mouse.LOW], False, False, 'L*'),
    ([Mouse.HIGH, Mouse.LOW], False, False, 'H*L'),
    ([Mouse.LOW, Mouse.HIGH, Mouse.LOW], False, False, 'L*HL'),
    ([Mouse.LOW], True, False, 'L%'),
    ([Mouse.HIGH, Mouse.LOW], True, False, 'L%'),
    ([Mouse.HIGH, Mouse.LOW, Mouse.HIGH], True, False, 'H*L H%'),
    ([Mouse.HIGH], True, True, '%H'),
    ([Mouse.MID], True, True, '%'),
    ([Mouse.HIGH, Mouse.HIGH + 25], False, True, 'H*!H'),
])
def test_gestures(mouse_window, ys, double, hold, expected):
    w, mouse = mouse_window
    mouse.gesture(*ys, double=double, hold=hold)
    result = annotations(w)  # a label with a space (H*L H%) becomes two bubbles
    assert ' '.join(label for _, label in result) == expected  # in particular, nothing from a double-click's first click
    if len(result) == 1:  # (splitting shifts the parts)
        rect = w.transcription_panel.spectrogram_rect()
        expected_ms = (mouse.x - rect.left()) / rect.width() * w.audioplayer.duration_ms
        assert result[0][0] == pytest.approx(expected_ms, abs=10)


def test_gesture_modifiers(mouse_window):
    w, mouse = mouse_window
    mouse.gesture(Mouse.HIGH, Mouse.LOW, modifiers=Qt.KeyboardModifier.ControlModifier)
    mouse.gesture(Mouse.LOW, modifiers=Qt.KeyboardModifier.ShiftModifier)
    assert sorted(label for _, label in annotations(w)) == ['!H*L', 'L*?']


def test_no_gestures_below_spectrogram(mouse_window):
    w, mouse = mouse_window
    mouse.gesture(300, 350)
    assert annotations(w) == []
