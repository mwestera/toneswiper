"""
Smoke tests of the main window, simulating key presses (needs pytest-qt and a display, or QT_QPA_PLATFORM=offscreen).
"""
import json
import logging

import pytest

pytest.importorskip('pytestqt')
try:
    from PyQt6.QtCore import Qt, QSettings
    from toneswiper import window, events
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
