"""
The main window: keyboard controls for playback and ToDI transcription, switching files, loading/saving.
"""
import os
import json
import logging
import threading

from PyQt6.QtCore import Qt, QObject, QEvent, QSettings, QTimer
from PyQt6.QtGui import QShortcut, QKeySequence, QActionGroup
from PyQt6.QtWidgets import QApplication, QWidget, QMainWindow, QVBoxLayout, QLabel, QMessageBox, QHBoxLayout, QToolButton, QMenu, QFileDialog, QInputDialog

from .. import io, measurements, scheme
from ..audioplayer import AudioPlayer
from .panel import TranscriptionPanel
from .widgets import HelpOverlay

logger = logging.getLogger('toneswiper')


class Keys:
    """Keys for navigation and playback (annotation keys are defined by the scheme, e.g., todi.py)."""
    PAUSE = {Qt.Key.Key_Space}
    FORWARD = {Qt.Key.Key_Greater, Qt.Key.Key_Period}
    BACKWARD = {Qt.Key.Key_Less, Qt.Key.Key_Comma}
    SLOWER = {Qt.Key.Key_Minus, Qt.Key.Key_Underscore}
    FASTER = {Qt.Key.Key_Plus, Qt.Key.Key_Equal}
    NEXT = {Qt.Key.Key_PageDown}
    PREVIOUS = {Qt.Key.Key_PageUp}
    MOREDELAY = {Qt.Key.Key_BracketLeft}
    LESSDELAY = {Qt.Key.Key_BracketRight}
    HOME = {Qt.Key.Key_Home}
    END = {Qt.Key.Key_End}


_MODIFIER_FLAGS = {
    Qt.Key.Key_Control: Qt.KeyboardModifier.ControlModifier,
    Qt.Key.Key_Shift: Qt.KeyboardModifier.ShiftModifier,
    Qt.Key.Key_Alt: Qt.KeyboardModifier.AltModifier,
    Qt.Key.Key_Meta: Qt.KeyboardModifier.MetaModifier,
}


def scheme_keys() -> tuple[dict, dict]:
    """
    The current scheme's keys: Qt key -> symbol, and for modifier keys, Qt key -> keyboard modifier flag.
    """
    keys = {getattr(Qt.Key, name): symbol for name, symbol in scheme.current.KEY_SYMBOLS.items()}
    modifier_keys = {key: _MODIFIER_FLAGS[key] for key, symbol in keys.items() if symbol in scheme.current.MODIFIER_SYMBOLS}
    return keys, modifier_keys


class StatusBarHandler(logging.Handler):
    """
    Shows warnings and errors (from the 'toneswiper' logger) in the window's status bar for a while.
    """
    def __init__(self, status_bar):
        super().__init__(logging.WARNING)
        self.status_bar = status_bar

    def emit(self, record):
        if threading.current_thread() is not threading.main_thread():  # (Qt widgets only from the GUI thread)
            return
        try:
            self.status_bar.showMessage(record.getMessage(), 8000)
        except RuntimeError:  # the window is gone (e.g., closed without closeEvent)
            logger.removeHandler(self)


class CurrentlyPressedKeysTracker(QObject):
    def __init__(self, modifier_keys, parent=None):
        super().__init__(parent)
        self.modifier_keys = modifier_keys  # not tracked: they're held during, rather than part of, a key sequence
        self.pressed_keys = set()

    def eventFilter(self, obj, event):
        if event.type() == QEvent.Type.KeyPress and not event.isAutoRepeat() and event.key() not in self.modifier_keys:
            self.pressed_keys.add(event.key())
        elif event.type() == QEvent.Type.KeyRelease and not event.isAutoRepeat():
            self.pressed_keys.discard(event.key())
        return False  # don't filter out, for processing further down

    def reset(self):
        self.pressed_keys = set()

class ToneSwiperWindow(QMainWindow):
    """
    Main window of the app, wrapping an AudioPlayer, Audioviewer and TextBubbleSceneView.
    Handles most keyboard controls for transcription and audioplayer.
    """

    COYOTE_TIME = 50
    AUTOSAVE_INTERVAL_MS = 15000

    def __init__(self, wavfiles: list[str], save_as_textgrids: str = None, save_as_json: str = None):
        """
        Takes a list of audio files to be annotated, and optionally where to load/save annotations from
        (textgrids or json). Sets up window layout, loads the first sound file, and sets up some
        bookkeeping for registering key sequences.
        """
        super().__init__()
        self.wavfiles = wavfiles
        self.durations_ms = {path: io.audio_duration_ms(path) for path in wavfiles}  # for writing textgrids
        self.save_as_textgrid_tier = save_as_textgrids
        self.save_as_json = save_as_json
        self.json_other_entries = {}  # annotations in the json file for other audio files: kept when saving

        # Warnings (e.g., invalid key sequences) are shown in the status bar too, not just in the terminal:
        self.statusBar().showMessage('Press F1 for help.', 10000)
        self.status_handler = StatusBarHandler(self.statusBar())
        logger.addHandler(self.status_handler)

        # For registering ToDI transcription key sequences
        self.current_key_sequence = []
        self.current_key_times = []  # (symbol, ms) of each non-modifier key press, for placing the annotation
        self.annotation_keys, self.modifier_keys = scheme_keys()
        self.currently_pressed_keys_tracker = CurrentlyPressedKeysTracker(self.modifier_keys)
        QApplication.instance().installEventFilter(self.currently_pressed_keys_tracker)

        # Loading/saving
        self.transcriptions = [[] for _ in self.wavfiles]
        if self.save_as_json and os.path.exists(self.save_as_json):
            from_json = io.load_from_json(self.save_as_json)
            self.transcriptions, self.json_other_entries = io.match_json_entries(from_json, self.wavfiles, self.save_as_json)
        if self.save_as_textgrid_tier:
            from_textgrids = io.load_from_textgrids(self.wavfiles, self.save_as_textgrid_tier)
            self.transcriptions = [from_textgrids.get(wavfile, []) for wavfile in self.wavfiles]

        # Window layout
        self.setWindowTitle('ToneSwiper')
        central = QWidget()
        layout = QVBoxLayout(central)
        self.setCentralWidget(central)
        topwidget = QWidget()
        top_layout = QHBoxLayout(topwidget)
        layout.addWidget(topwidget)

        self.filename_label = QLabel('', self)
        self.filename_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        font = QApplication.font()
        font.setPointSize(14)
        self.filename_label.setFont(font)
        top_layout.addStretch(1)
        top_layout.addWidget(self.filename_label)

        self.playback_rate_label = QLabel('⏱ 1.0 ×', self)
        self.playback_rate_label.setAlignment(Qt.AlignmentFlag.AlignRight)
        font = QApplication.font()
        font.setPointSize(14)
        self.playback_rate_label.setFont(font)
        top_layout.addStretch(1)
        top_layout.addWidget(self.playback_rate_label)

        top_layout.addWidget(self.make_options_button())

        self.audioplayer = AudioPlayer()
        self.settings = QSettings('toneswiper', 'toneswiper')
        self.load_settings()
        self.transcription_panel = TranscriptionPanel(self.audioplayer)
        layout.addWidget(self.transcription_panel)
        if self.settings.contains('ZOOM'):
            self.transcription_panel.set_zoom(self.settings.value('ZOOM', type=float))
        self.set_delay_bar_mode(self.settings.value('DELAY_BAR', 'auto'), store=False)

        self.current_file_index = None
        self.transcription_loaded = False
        self.load_sound_by_index(0)

        # Help window: F1 opens/closes it (F1 and Escape also close it from within)
        self.help_box = HelpOverlay(self)
        QShortcut(QKeySequence("F1"), self, activated=self.help_box.toggle)
        screen_geom = QApplication.primaryScreen().availableGeometry()
        self.help_box.move(screen_geom.right() - self.help_box.width(), screen_geom.top())

        self.saved_snapshot = json.dumps(self.transcriptions)  # what's on disk, to write only upon changes
        self.autosave_timer = QTimer(self)
        self.autosave_timer.timeout.connect(self.autosave)
        self.autosave_timer.start(self.AUTOSAVE_INTERVAL_MS)

    def load_sound_by_index(self, idx: int, method: str = 'start') -> None:
        """
        For an index to a sound file, this function stores current annotations in memory, loads and plays
        the requested sound file, and (re)loads the corresponding audioviewer (spectrogram) and transcription
        panels (the latter only once the audio's duration is known).
        """

        self.currently_pressed_keys_tracker.reset()

        n_files = len(self.wavfiles)
        idx = idx % n_files

        if idx == self.current_file_index:
            return

        if self.transcription_loaded:  # also crucial in case of next/prev before it gets fully loaded
            self.autosave(while_editing=True)
            for item in self.transcription_panel.get_annotations():
                item.scene().removeItem(item)
        self.transcription_loaded = False

        self.current_file_index = idx
        current_wav_path = self.wavfiles[idx]

        self.update_filename_label()

        self.audioplayer.pause()
        self.audioplayer.load_file(current_wav_path)
        duration = self.audioplayer.duration_ms

        self.transcription_panel.load_visualisation_for_audio(current_wav_path, duration=duration)
        self.transcription_panel.add_annotations(self.transcriptions[self.current_file_index])
        self.transcription_panel.start_history(current_wav_path)
        self.transcription_loaded = True

        measurements.log('load_sound', method=method, path=current_wav_path, duration=duration,
                   framerate=self.audioplayer.sample_rate)

        for neighbor in (idx + 1, idx - 1):  # likely to be shown next
            path = self.wavfiles[neighbor % n_files]
            if path != current_wav_path:
                self.transcription_panel.prefetch_visualisation(path, self.durations_ms[path])

    def update_filename_label(self):
        label = f"📁 {self.wavfiles[self.current_file_index]} ({self.current_file_index + 1}/{len(self.wavfiles)})"
        if self.save_as_textgrid_tier:
            label += f', tier \'{self.save_as_textgrid_tier}\''
        elif not self.save_as_json:
            label += ' (not saving!)'
        self.filename_label.setText(label)

    def update_playback_rate_label(self):
        self.playback_rate_label.setText(f'⏱ {self.audioplayer.PLAYBACK_RATE:.1f} ×')

    def make_options_button(self) -> QToolButton:
        """
        A ⚙ button with a menu for choosing where to save, and resetting settings.
        """
        button = QToolButton(self)
        button.setText('⚙')
        button.setFocusPolicy(Qt.FocusPolicy.NoFocus)  # keep keyboard input (e.g., space) for the main window
        button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        menu = QMenu(button)
        menu.addAction('Save to JSON file…', self.choose_json_target)
        menu.addAction('Save to TextGrid files…', self.choose_textgrid_target)
        menu.addSeparator()
        delay_bar_menu = menu.addMenu('Delay bar (where keyboard annotations go)')
        self.delay_bar_actions = QActionGroup(self)
        for mode, text in TranscriptionPanel.DELAY_BAR_MODES.items():
            action = delay_bar_menu.addAction(text, lambda mode=mode: self.set_delay_bar_mode(mode))
            action.setCheckable(True)
            action.setData(mode)
            self.delay_bar_actions.addAction(action)
        menu.addSeparator()
        menu.addAction('Reset playback speed, delay, seek step and zoom', self.reset_settings)
        button.setMenu(menu)
        return button

    def choose_json_target(self) -> bool:
        """
        Lets the user choose a JSON file to save to (keeping any annotations for other audio files in it), and saves.
        Returns whether saved.
        """
        path, _ = QFileDialog.getSaveFileName(self, 'Save annotations to JSON file', 'annotations.json', 'JSON (*.json)')
        if not path:
            return False
        other_entries = {}
        if os.path.exists(path):
            try:
                _, other_entries = io.match_json_entries(io.load_from_json(path), self.wavfiles, path)
            except io.AnnotationFileError as e:
                QMessageBox.warning(self, 'Cannot use this file', str(e))
                return False
        self.save_as_json, self.save_as_textgrid_tier, self.json_other_entries = path, None, other_entries
        self.update_filename_label()
        measurements.log('choose_save_target', json=path)
        return self.save_now()

    def save_now(self) -> bool:
        """
        Saves everything to the chosen target, showing a warning if that fails. Returns whether saved.
        """
        self.store_current_transcription()
        try:
            self.write_to_file()
        except OSError as e:
            QMessageBox.warning(self, 'Could not save', f'Could not save the annotations: {e}')
            return False
        self.saved_snapshot = json.dumps(self.transcriptions)
        return True

    def choose_textgrid_target(self):
        tier, ok = QInputDialog.getText(self, 'Save annotations to TextGrid files',
                                        'Tier name (one .TextGrid file per audio file):', text='ToDI')
        tier = tier.strip()
        if not ok or not tier:
            return None
        existing = [path for path in self.wavfiles if io.textgrid_has_tier(io.textgrid_path_for(path), tier)]
        if existing:  # these annotations were not loaded at startup, so saving would overwrite them
            QMessageBox.warning(self, 'Tier already exists',
                                f'{len(existing)} TextGrid file(s) already have a tier \'{tier}\', e.g., '
                                f'{io.textgrid_path_for(existing[0])}.\n\nChoose another tier name, or restart with '
                                f'--textgrid {tier} to load and edit those annotations.')
            return None
        self.save_as_textgrid_tier, self.save_as_json = tier, None
        self.update_filename_label()
        self.save_now()
        measurements.log('choose_save_target', textgrid=tier)

    def set_delay_bar_mode(self, mode: str, store: bool = True):
        if mode not in TranscriptionPanel.DELAY_BAR_MODES:
            mode = 'auto'
        self.transcription_panel.set_delay_bar_mode(mode)
        for action in self.delay_bar_actions.actions():
            action.setChecked(action.data() == mode)
        if store:
            self.settings.setValue('DELAY_BAR', mode)
            measurements.log('delay_bar_mode', mode=mode)

    def load_settings(self):
        stored = {name: self.settings.value(name, type=float) for name in AudioPlayer.SETTINGS if self.settings.contains(name)}
        self.audioplayer.apply_settings(stored)
        self.update_playback_rate_label()

    def store_settings(self):
        for name, value in self.audioplayer.get_settings().items():
            self.settings.setValue(name, value)
        self.settings.setValue('ZOOM', self.transcription_panel.zoom)
        self.settings.sync()

    def reset_settings(self):
        self.audioplayer.apply_settings({})
        self.transcription_panel.set_zoom(1.0)
        self.update_playback_rate_label()
        self.store_settings()
        measurements.log('reset_settings', **self.playback_settings())

    def playback_settings(self) -> dict:
        """
        For event logging (ms of the original audio).
        """
        return {'playback_rate': self.audioplayer.PLAYBACK_RATE, 'ghost_delay': self.audioplayer.ghost_delay_ms(),
                'seek_step': self.audioplayer.seek_step_ms()}

    def log_seek(self, method: str):
        measurements.log('seek', method=method, position=self.audioplayer.position_ms())

    def keyPressEvent(self, event):
        """
        Handles most keyboard inputs, as defined in the Keys class, for controlling the audioplayer and
        for making the annotations.
        """
        key = event.key()

        if event.isAutoRepeat() and key not in Keys.FORWARD | Keys.BACKWARD:
            return

        if key == Qt.Key.Key_Escape and self.help_box.isVisible():
            self.help_box.close()
            return
        if key in Keys.PAUSE:
            self.currently_pressed_keys_tracker.reset()
            self.audioplayer.toggle_play_pause()
            measurements.log('play' if self.audioplayer.is_playing else 'pause', position=self.audioplayer.position_ms())
            return
        elif key in Keys.FORWARD:
            self.currently_pressed_keys_tracker.reset()
            if event.isAutoRepeat():
                self.audioplayer.scrub()
            self.audioplayer.seek_forward()
            self.log_seek('forward')
        elif key in Keys.BACKWARD:
            self.currently_pressed_keys_tracker.reset()
            if event.isAutoRepeat():
                self.audioplayer.scrub()
            self.audioplayer.seek_backward()
            self.log_seek('backward')
        elif key in Keys.MOREDELAY | Keys.LESSDELAY:
            more = key in Keys.MOREDELAY
            if event.modifiers() & Qt.KeyboardModifier.ControlModifier:
                self.audioplayer.increase_seek_step() if more else self.audioplayer.decrease_seek_step()
                measurements.log('change_seek_step', **self.playback_settings())
            elif not self.transcription_panel.reveal_delay_bar():  # (if it was hidden: only shown, this time)
                self.audioplayer.increase_ghost_delay() if more else self.audioplayer.decrease_ghost_delay()
                measurements.log('change_ghost_delay', **self.playback_settings())
        elif key in Keys.SLOWER | Keys.FASTER:
            if self.audioplayer.increase_playback_rate() if key in Keys.FASTER else self.audioplayer.decrease_playback_rate():
                measurements.log('change_playback_rate', **self.playback_settings())
            self.update_playback_rate_label()
        elif key in Keys.NEXT or (key == Qt.Key.Key_Right and event.modifiers() & Qt.KeyboardModifier.AltModifier):
            self.next()
        elif key in Keys.PREVIOUS or (key == Qt.Key.Key_Left and event.modifiers() & Qt.KeyboardModifier.AltModifier):
            self.prev()
        elif key in Keys.HOME:
            self.currently_pressed_keys_tracker.reset()
            self.audioplayer.seek_home()
            self.log_seek('home')
        elif key in Keys.END:
            self.currently_pressed_keys_tracker.reset()
            if (last_annotated_frame := self.transcription_panel.get_last_annotated_frame()) and (
                    self.audioplayer.estimate_current_position() == self.audioplayer.n_frames
                    or self.audioplayer.estimate_current_position() < last_annotated_frame):
                # i.e., if has a transcription AND is near start or at the end: skip to last annotation instead
                self.audioplayer.seek_position_absolute(last_annotated_frame)
                self.log_seek('last_annotation')
            else:
                self.audioplayer.seek_end()
                self.log_seek('end')
        elif key == Qt.Key.Key_Z and event.modifiers() & Qt.KeyboardModifier.ControlModifier:
            if event.modifiers() & Qt.KeyboardModifier.ShiftModifier:
                self.transcription_panel.redo()
            else:
                self.transcription_panel.undo()
            self.currently_pressed_keys_tracker.reset()
        elif key == Qt.Key.Key_Y and event.modifiers() & Qt.KeyboardModifier.ControlModifier:
            self.transcription_panel.redo()
            self.currently_pressed_keys_tracker.reset()
        elif key == Qt.Key.Key_X and event.modifiers() & Qt.KeyboardModifier.ControlModifier:
            self.transcription_panel.remove_all_annotations()
        elif key in self.annotation_keys:
            symbol = self.annotation_keys[key]
            self.current_key_sequence.append(symbol)
            for modifier_key, flag in self.modifier_keys.items():  # held modifiers count even if their own key press wasn't registered
                if key != modifier_key and event.modifiers() & flag:
                    self.current_key_sequence.append(self.annotation_keys[modifier_key])
            if symbol not in scheme.current.MODIFIER_SYMBOLS:
                time_ms = self.audioplayer.frame_to_original_ms(self.audioplayer.estimate_current_position() - self.audioplayer.actual_ghost_delay)
                if self.audioplayer.is_playing:
                    time_ms += int(self.COYOTE_TIME * self.audioplayer.PLAYBACK_RATE)
                self.current_key_times.append((symbol, time_ms))
        else:
            self.current_key_sequence = []
            self.current_key_times = []

        super().keyPressEvent(event)

    def keyReleaseEvent(self, event):
        """
        Key sequences are built up until no more keys are currently pressed. Then they are released and
        turned into a transcription, which if feasible results in a new text bubble in the transcription panel.
        """
        if event.isAutoRepeat():
            return

        if self.currently_pressed_keys_tracker.pressed_keys:  # Sequence not yet completed
            return

        if self.current_key_sequence and self.current_key_times:
            try:
                transcription = scheme.current.transcribe(self.current_key_sequence)
            except ValueError as e:
                logger.warning(e)
                measurements.log('invalid_key_sequence', keys=self.current_key_sequence)
            else:
                placements = [(part, time_ms / self.audioplayer.duration_ms)
                              for part, time_ms in scheme.current.align(transcription, self.current_key_times)]
                self.transcription_panel.add_transcription(placements, transcription, self.current_key_sequence)

        self.current_key_sequence = []
        self.current_key_times = []  # (symbol, ms) of each non-modifier key press, for placing the annotation


    def next(self):
        """
        Go to next audio file (modulo-ized).
        """
        self.load_sound_by_index((self.current_file_index + 1) % len(self.wavfiles), method='next')

    def prev(self):
        """
        Go to previous audio file (modulo-ized).
        """
        self.load_sound_by_index((self.current_file_index - 1) % len(self.wavfiles), method='previous')

    ASK_BEFORE_DISCARDING = True  # when closing with annotations, but no save target (off in tests)

    def closeEvent(self, event):
        """
        Upon closing the window, all annotations are saved (asking the user if that's not possible), then everything
        is shut down. Closing can be cancelled by the user.
        """
        self.audioplayer.pause()
        if not self.save():
            event.ignore()
            return
        self.transcription_panel.shutdown()
        self.autosave_timer.stop()
        self.store_settings()
        self.audioplayer.close()
        logger.removeHandler(self.status_handler)
        event.accept()

    def store_current_transcription(self):
        """
        Copies the text bubbles of the current file into self.transcriptions (in memory).
        """
        self.transcriptions[self.current_file_index] = [(b.relative_x * self.audioplayer.duration_ms, b.toPlainText())
                                                        for b in self.transcription_panel.get_annotations()]

    def autosave(self, while_editing=False):
        """
        Stores the current annotations in memory, and writes everything to file if anything changed (and a save
        target was chosen). Called on a timer, and when switching files; skipped while a bubble is being edited,
        unless while_editing.
        """
        if not self.transcription_loaded:
            return
        if not while_editing and any(bubble.hasFocus() for bubble in self.transcription_panel.get_annotations()):
            return
        self.store_current_transcription()
        snapshot = json.dumps(self.transcriptions)
        if snapshot == self.saved_snapshot:
            return
        try:
            if self.write_to_file():
                self.saved_snapshot = snapshot
        except OSError as e:  # tried again next time
            logger.error(f'Could not save the annotations: {e}')

    def write_to_file(self) -> bool:
        """
        Writes all transcriptions in memory to textgrids or the json file, if either was requested.
        Returns whether anything was written.
        """
        if self.save_as_textgrid_tier:
            io.write_to_textgrids(self.transcriptions,
                                  self.wavfiles,
                                  self.durations_ms,
                                  self.save_as_textgrid_tier)
        elif self.save_as_json:
            io.write_to_json(self.transcriptions_as_dict(), to_file=self.save_as_json)
        else:
            return False
        return True

    def transcriptions_as_dict(self) -> dict:
        return {**self.json_other_entries,
                **{str(file): transcription for file, transcription in zip(self.wavfiles, self.transcriptions)}}

    def print_annotations(self):
        """
        The last resort, when not saving: printing the annotations (as json) in the terminal.
        """
        try:
            io.write_to_json(self.transcriptions_as_dict(), to_file=None)
        except (OSError, ValueError) as e:  # e.g., no terminal anymore
            logger.error(f'Could not print the annotations either: {e}')

    def save(self) -> bool:
        """
        Final save, upon closing. If there's no save target, or saving fails, asks the user what to do; if the user
        chooses to close without saving, the annotations are printed in the terminal (as a last resort).
        Returns False if the user cancels closing.
        """
        self.store_current_transcription()
        while True:
            try:
                if self.write_to_file():
                    break
                if not self.ASK_BEFORE_DISCARDING or not any(self.transcriptions):
                    self.print_annotations()
                    break
                answer = QMessageBox.question(
                    self, 'Save annotations?', 'You haven\'t chosen where to save your annotations. Save them to a '
                    'JSON file?\n\n(If not, they will only be printed in the terminal.)',
                    QMessageBox.StandardButton.Save | QMessageBox.StandardButton.Discard | QMessageBox.StandardButton.Cancel,
                    QMessageBox.StandardButton.Save)
            except OSError as e:
                answer = QMessageBox.critical(
                    self, 'Could not save', f'Could not save the annotations: {e}\n\nTry again, or close without '
                    f'saving (they will then only be printed in the terminal)?',
                    QMessageBox.StandardButton.Retry | QMessageBox.StandardButton.Discard | QMessageBox.StandardButton.Cancel,
                    QMessageBox.StandardButton.Retry)
            if answer == QMessageBox.StandardButton.Save:
                if self.choose_json_target():
                    break
            elif answer == QMessageBox.StandardButton.Discard:
                self.print_annotations()
                break
            elif answer == QMessageBox.StandardButton.Cancel:
                return False
        measurements.log('save', transcriptions=self.transcriptions_as_dict())
        return True
