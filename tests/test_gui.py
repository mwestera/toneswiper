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
    from PyQt6.QtWidgets import QGraphicsPathItem, QGraphicsEllipseItem
    from toneswiper import measurements
    from toneswiper.gui import gestures
    from toneswiper.gui import window
except ImportError:  # no Qt
    pytest.skip('needs PyQt6', allow_module_level=True)


@pytest.fixture
def make_window(qtbot, fake_audio_stream, monkeypatch, make_audio, tmp_path):
    settings_path = str(tmp_path / 'settings.ini')  # don't touch the user's real settings
    from toneswiper import spectrogram
    monkeypatch.setattr(spectrogram.SpectrogramImages, 'prefetch', lambda *args: None)  # no background processes
    monkeypatch.setattr(window.ToneSwiperWindow, 'ASK_BEFORE_DISCARDING', False)  # no dialogs when closing
    # Dialogs would block the tests (e.g., when a test makes saving fail, also for closing at the end of the test):
    # answered automatically, unless a test sets its own answers.
    buttons = window.QMessageBox.StandardButton
    for dialog, answer in [('question', buttons.Discard), ('critical', buttons.Discard), ('warning', buttons.Ok)]:
        monkeypatch.setattr(window.QMessageBox, dialog, lambda *args, answer=answer: answer)
    monkeypatch.setattr(window, 'QSettings', lambda *args: QSettings(settings_path, QSettings.Format.IniFormat))

    def make(seconds=(2, 1), **kwargs):
        files = [make_audio('a.wav', seconds=seconds[0]), make_audio('b.wav', seconds=seconds[1])]
        w = window.ToneSwiperWindow(files, **kwargs)
        w.resize(1000, 500)  # (spectrogram at its minimum height, 200 px, as assumed by Mouse)
        qtbot.addWidget(w)
        w.audioplayer.pause()
        return w
    return make


@pytest.fixture
def event_log(tmp_path):
    log_dir = tmp_path / 'measurements'
    measurements.setup(enabled=True, arguments={}, log_dir=str(log_dir))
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
    player = w.audioplayer
    delay_ms = player.frame_to_original_ms(player.actual_ghost_delay)

    def at(ms):  # sets the playback position such that the ghost (annotation) position is at ms
        player.set_position(int((ms + delay_ms) * player.sample_rate_ms))

    at(500)
    qtbot.keyPress(w, Qt.Key.Key_Up)
    at(700)
    qtbot.keyPress(w, Qt.Key.Key_Down)
    qtbot.keyRelease(w, Qt.Key.Key_Up)
    at(1000)
    qtbot.keyPress(w, Qt.Key.Key_Up)
    at(1100)
    qtbot.keyPress(w, Qt.Key.Key_Right)
    for key in (Qt.Key.Key_Down, Qt.Key.Key_Up, Qt.Key.Key_Right):
        qtbot.keyRelease(w, key)
    # H*L H%: the accent at the first key (⬆), the boundary at the last tone key (second ⬆)
    [(accent_ms, accent), (boundary_ms, boundary)] = annotations(w)
    assert (accent, boundary) == ('H*L', 'H%')
    assert accent_ms == pytest.approx(500, abs=10) and boundary_ms == pytest.approx(1000, abs=10)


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
        monkeypatch.setattr(gestures, "time", SimpleNamespace(monotonic=lambda: self.now))
        self.x = panel.mapToScene(panel.viewport().rect().center()).x()  # somewhere in view

    def event(self, kind, y, dx=0, modifiers=Qt.KeyboardModifier.NoModifier, button=Qt.MouseButton.LeftButton):
        pos = QPointF(self.panel.mapFromScene(QPointF(self.x + dx, y)))
        none = Qt.MouseButton.NoButton
        buttons = none if kind == QEvent.Type.MouseButtonRelease else button
        button = none if kind == QEvent.Type.MouseMove else button
        return QMouseEvent(kind, pos, self.panel.viewport().mapToGlobal(pos), button, buttons, modifiers)

    def gesture(self, *ys, dx=0, hold=False, modifiers=Qt.KeyboardModifier.NoModifier):
        """
        Press at height ys[0], (optionally hold,) move along ys (with a little horizontal drift), then horizontally
        over dx (if any), and release.
        """
        self.panel.mousePressEvent(self.event(QEvent.Type.MouseButtonPress, ys[0]))
        if hold:
            self.now += .5
        moves = [(i, y0 + (y1 - y0) * i / 10) for y0, y1 in zip(ys, ys[1:]) for i in range(1, 11)]
        x_end = moves[-1][0] if moves else 0
        moves += [(x_end + dx * i / 10, ys[-1]) for i in range(1, 11)] if dx else []
        for move_x, move_y in moves:
            self.now += .01
            self.panel.mouseMoveEvent(self.event(QEvent.Type.MouseMove, move_y, dx=move_x))
        end_x, end_y = moves[-1] if moves else (0, ys[0])
        self.panel.mouseReleaseEvent(self.event(QEvent.Type.MouseButtonRelease, end_y, dx=end_x, modifiers=modifiers))


@pytest.fixture
def mouse_window(make_window, monkeypatch):
    w = make_window()
    w.show()
    return w, Mouse(w.transcription_panel, monkeypatch)


@pytest.mark.parametrize('ys, dx, hold, expected', [
    ([Mouse.HIGH], 0, False, 'H*'),
    ([Mouse.LOW], 0, False, 'L*'),
    ([Mouse.HIGH, Mouse.LOW], 0, False, 'H*L'),
    ([Mouse.LOW, Mouse.HIGH, Mouse.LOW], 0, False, 'L*HL'),
    ([Mouse.HIGH, Mouse.HIGH + 25], 0, True, 'H*!H'),
    ([Mouse.HIGH], 60, False, 'H%'),
    ([Mouse.MID], 60, False, '%'),
    ([Mouse.LOW], 60, True, 'L%'),
    ([Mouse.HIGH], -60, False, '%H'),
    ([Mouse.LOW], -60, False, '%L'),
])
def test_gestures(mouse_window, ys, dx, hold, expected):
    w, mouse = mouse_window
    mouse.gesture(*ys, dx=dx, hold=hold)
    [(position_ms, label)] = annotations(w)
    assert label == expected
    rect = w.transcription_panel.spectrogram_rect()
    assert position_ms == pytest.approx((mouse.x - rect.left()) / rect.width() * w.audioplayer.duration_ms, abs=10)


def test_gesture_modifiers(mouse_window):
    w, mouse = mouse_window
    mouse.gesture(Mouse.HIGH, Mouse.LOW, modifiers=Qt.KeyboardModifier.ControlModifier)
    mouse.gesture(Mouse.LOW, modifiers=Qt.KeyboardModifier.ShiftModifier)
    assert sorted(label for _, label in annotations(w)) == ['!H*L', 'L*?']


def test_no_gestures_below_spectrogram(mouse_window):
    w, mouse = mouse_window
    mouse.gesture(300, 350)
    assert annotations(w) == []


def test_gesture_traces_are_colored_and_fade(mouse_window, qtbot):
    w, mouse = mouse_window
    panel = w.transcription_panel
    panel.gesture_input.FADE_MS = 100

    def gesture_items():
        traces = [item for item in panel.scene().items()
                  if isinstance(item, QGraphicsPathItem) and not item.path().isEmpty()]
        dots = [item for item in panel.scene().items() if isinstance(item, QGraphicsEllipseItem) and item.isVisible()]
        return traces, dots

    mouse.gesture(Mouse.HIGH, dx=60)  # H%: a trace
    mouse.gesture(Mouse.LOW)  # L*: a dot
    [trace], [dot] = gesture_items()
    assert trace.pen().color().rgb() == panel.gesture_input.COLORS['right_boundary'].rgb()
    assert dot.brush().color().rgb() == panel.gesture_input.COLORS['accent'].rgb()
    assert trace.pen().color().alpha() < 255  # semitransparent
    qtbot.waitUntil(lambda: gesture_items() == ([], []), timeout=2000)  # faded out and removed


def test_bubble_colors(make_window, qtbot):
    from toneswiper.gui.textbubbles import BACKGROUND_COLORS
    w = make_window()
    w.audioplayer.set_position(w.audioplayer.sample_rate)
    press_together(qtbot, w, Qt.Key.Key_Up, Qt.Key.Key_Down, Qt.Key.Key_Right)  # H*L L%: two bubbles
    labels = {bubble.toPlainText() for bubble in w.transcription_panel.get_annotations()}
    assert labels == {"H*L", "L%"}
    assert BACKGROUND_COLORS['accent'] != BACKGROUND_COLORS['right_boundary']
    w.transcription_panel.grab()  # paints the bubbles at least once without errors


def test_quick_clicks_and_right_clicks(mouse_window):
    w, mouse = mouse_window
    panel = w.transcription_panel
    panel.mousePressEvent(mouse.event(QEvent.Type.MouseButtonPress, Mouse.HIGH))
    panel.mouseReleaseEvent(mouse.event(QEvent.Type.MouseButtonRelease, Mouse.HIGH))
    panel.mouseDoubleClickEvent(mouse.event(QEvent.Type.MouseButtonDblClick, Mouse.LOW))  # (a quick second click)
    panel.mouseReleaseEvent(mouse.event(QEvent.Type.MouseButtonRelease, Mouse.LOW))
    assert sorted(label for _, label in annotations(w)) == ['H*', 'L*']  # each click counts, without delay
    right = Qt.MouseButton.RightButton
    panel.mousePressEvent(mouse.event(QEvent.Type.MouseButtonPress, Mouse.HIGH, button=right))
    panel.mouseReleaseEvent(mouse.event(QEvent.Type.MouseButtonRelease, Mouse.HIGH, button=right))
    assert len(annotations(w)) == 2  # right clicks are not gestures


def test_bubbles_at_the_edges_are_within_the_scene(make_window, qtbot):
    w = make_window()
    press_together(qtbot, w, Qt.Key.Key_Down, Qt.Key.Key_Right)  # L% at the very start
    w.audioplayer.seek_end()
    press_together(qtbot, w, Qt.Key.Key_Up)  # at the very end
    scene_rect = w.transcription_panel.scene().sceneRect()
    for bubble in w.transcription_panel.get_annotations():
        assert scene_rect.contains(bubble.sceneBoundingRect())


def test_tab_seeks_to_bubble_out_of_view(make_window, qtbot):
    w = make_window(seconds=(30, 1))  # long enough not to fit in view
    w.show()
    qtbot.waitExposed(w)
    panel = w.transcription_panel
    panel.add_transcription([('H*', 0.9)], 'H*', ['H'])  # at 27 s
    w.audioplayer.seek_home()
    qtbot.wait(50)  # the view follows the playback position
    panel.tab_to_bubble()
    assert w.audioplayer.position_ms() == pytest.approx(27000, abs=20)
    qtbot.wait(50)
    seeks = []
    original_seek = w.audioplayer.seek_position_absolute
    w.audioplayer.seek_position_absolute = lambda frame: seeks.append(frame) or original_seek(frame)
    panel.tab_to_bubble()  # the same (only) bubble, now in view: no seeking
    assert seeks == []


@pytest.fixture
def bubble_window(make_window, qtbot, event_log):
    w = make_window()
    w.resize(1000, 500)
    w.show()
    qtbot.waitExposed(w)
    panel = w.transcription_panel
    panel.add_transcription([('H*', 0.5)], 'H*', ['H'])
    [bubble] = panel.get_annotations()
    return w, panel, bubble


def actions(event_log):
    return [row['action'] for row in event_log()]


def test_edit_bubble_by_typing(bubble_window, qtbot, event_log):
    w, panel, bubble = bubble_window
    bubble.setFocus()
    qtbot.wait(20)  # focusing selects all text (after a moment)
    qtbot.keyClicks(panel.viewport(), '!H*')
    qtbot.keyClick(panel.viewport(), Qt.Key.Key_Return)
    assert [b.toPlainText() for b in panel.get_annotations()] == ['!H*']
    [edit] = [row for row in event_log() if row['action'] == 'edit_annotation']
    assert (edit['before'], edit['after'], edit['id']) == ('H*', '!H*', bubble.id)


def test_move_bubble_with_shift_arrow(bubble_window, qtbot, event_log):
    w, panel, bubble = bubble_window
    bubble.setFocus()
    before = bubble.relative_x
    qtbot.keyClick(panel.viewport(), Qt.Key.Key_Right, Qt.KeyboardModifier.ShiftModifier)
    assert bubble.relative_x > before
    assert 'move_annotation' in actions(event_log)


def test_drag_bubble_with_mouse(bubble_window, event_log):
    w, panel, bubble = bubble_window
    start = bubble.sceneBoundingRect().center()

    def send(kind, scene_point):
        pos = QPointF(panel.mapFromScene(scene_point))
        left, none = Qt.MouseButton.LeftButton, Qt.MouseButton.NoButton
        button = none if kind == QEvent.Type.MouseMove else left
        buttons = none if kind == QEvent.Type.MouseButtonRelease else left
        handler = {QEvent.Type.MouseButtonPress: panel.mousePressEvent, QEvent.Type.MouseMove: panel.mouseMoveEvent,
                   QEvent.Type.MouseButtonRelease: panel.mouseReleaseEvent}[kind]
        handler(QMouseEvent(kind, pos, panel.viewport().mapToGlobal(pos), button, buttons, Qt.KeyboardModifier.NoModifier))

    before = bubble.relative_x
    send(QEvent.Type.MouseButtonPress, start)
    for dx in range(5, 45, 5):
        send(QEvent.Type.MouseMove, start + QPointF(dx, 0))
    send(QEvent.Type.MouseButtonRelease, start + QPointF(40, 0))
    assert bubble.relative_x > before
    assert 'move_annotation' in actions(event_log)
    assert annotations(w)  # not turned into a gesture: bubbles are below the spectrogram


def test_delete_bubble_with_right_click(bubble_window, event_log):
    from PyQt6.QtGui import QContextMenuEvent
    w, panel, bubble = bubble_window
    pos = panel.mapFromScene(bubble.sceneBoundingRect().center())
    panel.contextMenuEvent(QContextMenuEvent(QContextMenuEvent.Reason.Mouse, pos, panel.viewport().mapToGlobal(pos)))
    assert annotations(w) == []
    assert 'delete_annotation' in actions(event_log)


def test_scrolls_only_count_as_users_while_window_is_open(make_window, qtbot):
    w = make_window()
    w.show()
    qtbot.waitExposed(w)
    panel = w.transcription_panel
    panel.scrollContentsBy(-90, 0)  # as by the user: seeks (90 px = 0.5 s)
    assert w.audioplayer.position_ms() == pytest.approx(500, abs=20)
    w.close()  # closes the audio player too
    panel.scrollContentsBy(-90, 0)  # e.g., by Qt while the window is being destroyed: no seeking (nor errors)
    panel.centerOn(QPointF(100, 0))


def ctrl(qtbot, w, key, shift=False):
    modifiers = Qt.KeyboardModifier.ControlModifier
    if shift:
        modifiers |= Qt.KeyboardModifier.ShiftModifier
    qtbot.keyClick(w, key, modifiers)


def labels(w):
    return [label for _, label in annotations(w)]


def test_undo_redo_adding(make_window, qtbot):
    w = make_window()
    w.audioplayer.set_position(w.audioplayer.sample_rate)
    press_together(qtbot, w, Qt.Key.Key_Up)
    press_together(qtbot, w, Qt.Key.Key_Down)
    assert sorted(labels(w)) == ['H*', 'L*']
    ctrl(qtbot, w, Qt.Key.Key_Z)
    assert labels(w) == ['H*']
    ctrl(qtbot, w, Qt.Key.Key_Z)
    assert labels(w) == []
    ctrl(qtbot, w, Qt.Key.Key_Z)  # nothing more to undo
    assert labels(w) == []
    ctrl(qtbot, w, Qt.Key.Key_Z, shift=True)
    assert labels(w) == ['H*']
    ctrl(qtbot, w, Qt.Key.Key_Y)
    assert sorted(labels(w)) == ['H*', 'L*']


def test_undo_editing_moving_deleting(bubble_window, qtbot):
    from PyQt6.QtGui import QContextMenuEvent
    w, panel, bubble = bubble_window
    start = bubble.relative_x
    bubble.setFocus()
    qtbot.keyClick(panel.viewport(), Qt.Key.Key_Right, Qt.KeyboardModifier.ShiftModifier)  # move
    moved = bubble.relative_x
    qtbot.keyClick(panel.viewport(), Qt.Key.Key_Return)
    qtbot.wait(10)
    bubble = panel.get_annotations()[0]
    bubble.setFocus()
    qtbot.wait(20)
    qtbot.keyClicks(panel.viewport(), 'L*')  # edit
    qtbot.keyClick(panel.viewport(), Qt.Key.Key_Return)
    qtbot.wait(10)
    pos = panel.mapFromScene(panel.get_annotations()[0].sceneBoundingRect().center())
    panel.contextMenuEvent(QContextMenuEvent(QContextMenuEvent.Reason.Mouse, pos, panel.viewport().mapToGlobal(pos)))  # delete
    qtbot.wait(10)
    assert labels(w) == []

    panel.undo()
    assert labels(w) == ['L*']
    panel.undo()
    assert labels(w) == ['H*'] and panel.get_annotations()[0].relative_x == pytest.approx(moved)
    panel.undo()
    assert panel.get_annotations()[0].relative_x == pytest.approx(start)
    panel.redo()
    panel.redo()
    panel.redo()
    assert labels(w) == []


def test_undo_remove_all(make_window, qtbot):
    w = make_window()
    w.audioplayer.set_position(w.audioplayer.sample_rate)
    press_together(qtbot, w, Qt.Key.Key_Up, Qt.Key.Key_Down, Qt.Key.Key_Right)
    ctrl(qtbot, w, Qt.Key.Key_X)
    assert labels(w) == []
    ctrl(qtbot, w, Qt.Key.Key_Z)
    assert sorted(labels(w)) == ['H*L', 'L%']


def test_undo_history_per_file(make_window, qtbot):
    w = make_window()
    w.audioplayer.set_position(w.audioplayer.sample_rate)
    press_together(qtbot, w, Qt.Key.Key_Up)
    qtbot.keyClick(w, Qt.Key.Key_PageDown)  # next file
    ctrl(qtbot, w, Qt.Key.Key_Z)  # nothing to undo here
    qtbot.keyClick(w, Qt.Key.Key_PageUp)  # back
    assert labels(w) == ['H*']
    ctrl(qtbot, w, Qt.Key.Key_Z)
    assert labels(w) == []


def test_help_opens_and_closes(make_window, qtbot):
    w = make_window()
    w.show()
    help_box = w.help_box
    help_box.toggle()  # = F1
    assert help_box.isVisible()
    help_box.toggle()
    assert not help_box.isVisible()
    help_box.toggle()
    qtbot.keyClick(help_box, Qt.Key.Key_Escape)  # within the help window
    assert not help_box.isVisible()
    help_box.toggle()
    qtbot.keyClick(help_box, Qt.Key.Key_F1)
    assert not help_box.isVisible()
    help_box.toggle()
    qtbot.keyClick(w, Qt.Key.Key_Escape)  # in the main window
    assert not help_box.isVisible()


def test_cursor_bar_only_over_spectrogram(make_window, qtbot, monkeypatch):
    from toneswiper.gui import panel as panel_module
    w = make_window()
    w.show()
    qtbot.waitExposed(w)
    panel = w.transcription_panel

    def cursor_at(scene_x):
        global_pos = panel.viewport().mapToGlobal(panel.mapFromScene(QPointF(scene_x, 100)))
        monkeypatch.setattr(panel_module, 'QCursor', SimpleNamespace(pos=lambda: global_pos))
        panel.refresh()
        return panel.cursor_bar.isVisible()

    assert cursor_at(100)
    assert not cursor_at(-40)  # in the margin before the start of the audio


def test_json_keeps_annotations_of_other_files(make_window, qtbot, tmp_path):
    json_path = tmp_path / 'out.json'
    json_path.write_text(json.dumps({'other.wav': [[100, 'H*']]}))
    w = make_window(save_as_json=str(json_path))
    w.audioplayer.set_position(w.audioplayer.sample_rate)
    press_together(qtbot, w, Qt.Key.Key_Up)
    w.close()
    saved = json.loads(json_path.read_text())
    assert saved['other.wav'] == [[100, 'H*']] and [label for _, label in saved[w.wavfiles[0]]] == ['H*']


def test_failing_autosave_doesnt_crash(make_window, qtbot, tmp_path, monkeypatch):
    from toneswiper import io
    w = make_window(save_as_json=str(tmp_path / 'out.json'))
    w.audioplayer.set_position(w.audioplayer.sample_rate)
    press_together(qtbot, w, Qt.Key.Key_Up)

    original_write = io.write_to_json

    def fail_to_file(data, to_file):
        if to_file is not None:
            raise OSError('disk full')
        original_write(data, to_file)
    monkeypatch.setattr(io, 'write_to_json', fail_to_file)
    w.autosave()
    assert 'Could not save' in w.statusBar().currentMessage()


def test_closing_when_saving_fails(make_window, qtbot, tmp_path, monkeypatch, capsys):
    from toneswiper import io
    w = make_window(save_as_json=str(tmp_path / 'out.json'))
    w.show()
    w.audioplayer.set_position(w.audioplayer.sample_rate)
    press_together(qtbot, w, Qt.Key.Key_Up)
    original_write = io.write_to_json

    def fail_to_file(data, to_file):
        if to_file is not None:
            raise OSError('disk full')
        original_write(data, to_file)
    monkeypatch.setattr(io, 'write_to_json', fail_to_file)
    answers = [window.QMessageBox.StandardButton.Cancel, window.QMessageBox.StandardButton.Discard]
    monkeypatch.setattr(window.QMessageBox, 'critical', lambda *args: answers.pop(0))
    w.close()
    assert w.isVisible()  # cancelled
    w.close()
    assert not w.isVisible()  # closed without saving: annotations printed as a last resort
    assert '"H*"' in capsys.readouterr().out


def test_asks_before_discarding(make_window, qtbot, monkeypatch):
    w = make_window()  # no save target
    w.show()
    w.audioplayer.set_position(w.audioplayer.sample_rate)
    press_together(qtbot, w, Qt.Key.Key_Up)
    monkeypatch.setattr(window.ToneSwiperWindow, 'ASK_BEFORE_DISCARDING', True)
    monkeypatch.setattr(window.QMessageBox, 'question', lambda *args: window.QMessageBox.StandardButton.Cancel)
    w.close()
    assert w.isVisible()
    monkeypatch.setattr(window.QMessageBox, 'question', lambda *args: window.QMessageBox.StandardButton.Discard)
    w.close()
    assert not w.isVisible()


def ctrl_wheel(panel, notches):
    from PyQt6.QtGui import QWheelEvent
    from PyQt6.QtCore import QPoint
    pos = QPointF(panel.viewport().rect().center())
    event = QWheelEvent(pos, panel.viewport().mapToGlobal(pos), QPoint(0, 0), QPoint(0, 120 * notches),
                        Qt.MouseButton.NoButton, Qt.KeyboardModifier.ControlModifier, Qt.ScrollPhase.NoScrollPhase, False)
    panel.wheelEvent(event)


def test_zoom(make_window, qtbot):
    w = make_window()
    w.show()
    panel = w.transcription_panel
    panel.add_transcription([('H*', 0.5)], 'H*', ['H'])
    [(time_before, _)] = annotations(w)
    width_before = panel.spectrogram_rect().width()
    position_before = w.audioplayer.position_ms()

    ctrl_wheel(panel, 3)  # zoom in: 1.25 ** 3
    assert panel.zoom == pytest.approx(1.25 ** 3)
    assert panel.spectrogram_rect().width() == pytest.approx(width_before * 1.25 ** 3, abs=1)
    assert panel.text_bubble_scene.timeline_width == pytest.approx(width_before * 1.25 ** 3, abs=1)
    [(time_after, _)] = annotations(w)
    assert time_after == pytest.approx(time_before, abs=5)  # the annotation stays at its time
    assert w.audioplayer.position_ms() == pytest.approx(position_before, abs=5)  # zooming doesn't seek

    ctrl_wheel(panel, -100)  # zoom out: limited
    assert panel.zoom == panel.MIN_ZOOM


def test_zoom_is_remembered(make_window, qtbot):
    w = make_window()
    ctrl_wheel(w.transcription_panel, 2)
    w.close()
    w2 = make_window()
    assert w2.transcription_panel.zoom == pytest.approx(1.25 ** 2)
    w2.reset_settings()
    assert w2.transcription_panel.zoom == 1


def test_delay_bar_auto_hides_with_gestures(mouse_window, qtbot):
    w, mouse = mouse_window
    panel = w.transcription_panel
    panel.DELAY_BAR_FADE_MS = 10
    for _ in range(panel.DELAY_BAR_AUTO_HIDE - 1):
        mouse.gesture(Mouse.HIGH)
    assert not panel.delay_bar_hidden()
    mouse.gesture(Mouse.LOW)
    qtbot.waitUntil(lambda: panel.ghost_bar.opacity() == 0, timeout=1000)  # faded out

    delay = w.audioplayer.GHOST_DELAY_FRAMES
    qtbot.keyClick(w, Qt.Key.Key_BracketLeft)  # first press: only shows the bar
    assert not panel.delay_bar_hidden() and w.audioplayer.GHOST_DELAY_FRAMES == delay
    qtbot.keyClick(w, Qt.Key.Key_BracketLeft)  # then: changes the delay
    assert w.audioplayer.GHOST_DELAY_FRAMES > delay

    for _ in range(panel.DELAY_BAR_AUTO_HIDE):
        mouse.gesture(Mouse.HIGH)
    qtbot.waitUntil(panel.delay_bar_hidden, timeout=1000)
    press_together(qtbot, w, Qt.Key.Key_Up)  # a keyboard annotation: shown right away
    assert panel.ghost_bar.opacity() == 1


def test_delay_bar_modes(mouse_window, qtbot):
    w, mouse = mouse_window
    panel = w.transcription_panel
    w.set_delay_bar_mode('always')
    for _ in range(panel.DELAY_BAR_AUTO_HIDE + 1):
        mouse.gesture(Mouse.HIGH)
    assert not panel.delay_bar_hidden()
    w.set_delay_bar_mode('never')
    assert panel.delay_bar_hidden()
    delay = w.audioplayer.GHOST_DELAY_FRAMES
    qtbot.keyClick(w, Qt.Key.Key_BracketLeft)  # changes the delay, still hidden
    assert w.audioplayer.GHOST_DELAY_FRAMES > delay and panel.delay_bar_hidden()


def test_delay_bar_mode_is_remembered(make_window):
    w = make_window()
    w.set_delay_bar_mode('never')
    w.close()
    w2 = make_window()
    assert w2.transcription_panel.delay_bar_mode == 'never'
    assert [a.data() for a in w2.delay_bar_actions.actions() if a.isChecked()] == ['never']


def test_spectrogram_height_follows_window(make_window, qtbot):
    w = make_window()
    w.show()
    panel = w.transcription_panel
    panel.add_transcription([('H*', 0.5)], 'H*', ['H'])
    assert panel.spectrogram_rect().height() == panel.SPECTROGRAM_HEIGHT  # minimum
    w.resize(1000, 1000)
    qtbot.waitUntil(lambda: panel.spectrogram_rect().height() == 300, timeout=1000)  # 30% of the window
    [bubble] = panel.get_annotations()
    assert bubble.pos().y() >= 300  # below the spectrogram
    w.resize(1000, 400)
    qtbot.waitUntil(lambda: panel.spectrogram_rect().height() == panel.SPECTROGRAM_HEIGHT, timeout=1000)


def test_spectrogram_at_the_top(make_window, qtbot):
    w = make_window()
    w.resize(1000, 1200)  # much taller than the scene
    w.show()
    qtbot.waitExposed(w)
    panel = w.transcription_panel
    top = panel.mapFromScene(panel.spectrogram_rect().topLeft()).y()
    assert top <= 1  # at the top of the view, not centered vertically


def test_closing_survives_failing_last_resort(make_window, qtbot, tmp_path, monkeypatch):
    from toneswiper import io
    w = make_window(save_as_json=str(tmp_path / 'out.json'))
    w.audioplayer.set_position(w.audioplayer.sample_rate)
    press_together(qtbot, w, Qt.Key.Key_Up)

    def fail(*args, **kwargs):  # writing to the file fails, and so does printing in the terminal
        raise OSError('disk full; no terminal')
    monkeypatch.setattr(io, 'write_to_json', fail)
    w.close()  # (dialog answered: close without saving)
    assert not w.isVisible()
