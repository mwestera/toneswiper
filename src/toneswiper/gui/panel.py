"""
The scrolling panel showing the spectrogram, playback position bars and annotation bubbles.
"""
import logging

from PyQt6.QtCore import Qt, QTimer, QPointF, QVariantAnimation
from PyQt6.QtWidgets import QGraphicsView, QGraphicsLineItem, QMessageBox
from PyQt6.QtGui import QPainter, QKeyEvent, QPen, QColor, QCursor, QTransform

from .textbubbles import TextBubbleScene, TextBubble, ROW_HEIGHT, ROWS
from .gestures import GestureInput
from ..history import History
from .. import measurements, spectrogram
from . import widgets

logger = logging.getLogger('toneswiper')


class TranscriptionPanel(QGraphicsView):
    """
    Completing the PyQt graphics hierarchy of a view, a scene, and the graphic objects it contains, in this case
    text bubbles representing annotations.
    Overrides scrolling behavior; passes keypresses down to the containing TextBubble objects (when focused).
    """

    PX_PER_S = 180  # at zoom 1; also the resolution at which spectrograms are rendered
    MIN_ZOOM, MAX_ZOOM = .25, 8
    DELAY_BAR_MODES = {'auto': 'Automatic (hide while only using gestures)', 'always': 'Always show', 'never': 'Never show'}
    DELAY_BAR_AUTO_HIDE = 5  # gesture annotations in a row, after which the delay bar fades out ('auto' mode)
    DELAY_BAR_FADE_MS = 1000
    ZOOM_STEP = 1.25  # per notch of the mouse wheel (with Ctrl)
    PADDING = 30
    SCENE_MARGIN = 80  # beyond the start and end of the audio, so that bubbles there aren't cut off
    SPECTROGRAM_HEIGHT = 200  # as rendered, and the minimum as shown
    SPECTROGRAM_FRACTION = .3  # of the window's height, as shown (if more than SPECTROGRAM_HEIGHT)

    PROGRESS_LINE_PEN = QPen(QColor(255, 255, 255, 150), 3)
    TRANSCRIPTION_LINE_PEN = QPen(QColor(100, 255, 255, 150), 3)
    CURSOR_LINE_PEN = QPen(QColor(255, 255, 0, 150), 1)

    REFRESH_TIME = 12

    def __init__(self, audioplayer):
        """
        Sets a new TextBubbleScene as its viewed scene, prepares for spectrogram and moving
        vertical bars.
        """
        scene = self.text_bubble_scene = TextBubbleScene()
        super().__init__(scene)

        self.setViewportMargins(self.PADDING, 10, self.PADDING, 10)
        self.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignHCenter)  # spectrogram at the top
        self.setRenderHint(QPainter.RenderHint.Antialiasing)

        self.audioplayer = audioplayer
        self.spectrogram = None  # the graphics item
        self.zoom = 1.0  # horizontal: the spectrogram image is stretched, bubbles are placed accordingly
        self.spectrogram_height = self.SPECTROGRAM_HEIGHT  # as shown (stretched to it), see resizeEvent
        self.delay_bar_mode = 'auto'
        self.gestures_in_a_row = 0  # annotations made by gestures since the last one by keyboard
        self.delay_bar_fade = None  # animation
        self.spectrogram_images = spectrogram.SpectrogramImages()

        # Lines that will be moving:
        self.playback_bar = QGraphicsLineItem()
        self.ghost_bar = QGraphicsLineItem()
        self.cursor_bar = QGraphicsLineItem()

        self.playback_bar.setPen(self.PROGRESS_LINE_PEN)
        self.ghost_bar.setPen(self.TRANSCRIPTION_LINE_PEN)
        self.cursor_bar.setPen(self.CURSOR_LINE_PEN)

        scene.addItem(self.playback_bar)
        scene.addItem(self.ghost_bar)
        scene.addItem(self.cursor_bar)

        self.timer = QTimer()
        self.timer.timeout.connect(self.refresh)
        self.timer.start(self.REFRESH_TIME)

        self.gesture_input = GestureInput(self)  # mouse gestures on the spectrogram

        # Undo/redo, per audio file:
        self.histories = {}  # path -> History of annotation states
        self.history = None  # of the current file
        scene.annotations_changed = self.record_history

        # To override scrolling behavior:
        self.setHorizontalScrollBar(widgets.InterceptingScrollBar(Qt.Orientation.Horizontal, self, self.scroll_bar_interceptor))
        self._is_scrolling_from_code = False
        self.closing = False  # see shutdown()

    def shutdown(self):
        """
        To be called when closing: stops updating, rendering ahead, and treating scrolls as the user's.
        """
        self.closing = True
        self.timer.stop()
        self.gesture_input.cancel()
        self.spectrogram_images.shutdown()

    # The delay ('ghost') bar, which shows where keyboard annotations go; with gestures it's not needed.
    def set_delay_bar_mode(self, mode: str):
        """
        'auto': hidden after DELAY_BAR_AUTO_HIDE annotations by gesture in a row, shown again upon keyboard use;
        'always'; or 'never'.
        """
        self.delay_bar_mode = mode
        if mode == 'never' or (mode == 'auto' and self.gestures_in_a_row >= self.DELAY_BAR_AUTO_HIDE):
            self.set_delay_bar_opacity(0.0)
        else:
            self.set_delay_bar_opacity(1.0)

    def delay_bar_hidden(self) -> bool:
        return self.ghost_bar.opacity() < 1.0

    def set_delay_bar_opacity(self, opacity: float):
        if self.delay_bar_fade is not None:
            self.delay_bar_fade.stop()
            self.delay_bar_fade = None
        self.ghost_bar.setOpacity(opacity)

    def note_annotation(self, method: str):
        """
        To be called for each annotation added by hotkeys or gesture: hides/shows the delay bar ('auto' mode).
        """
        if method == 'gesture':
            self.gestures_in_a_row += 1
            if (self.delay_bar_mode == 'auto' and self.gestures_in_a_row >= self.DELAY_BAR_AUTO_HIDE
                    and not self.delay_bar_hidden()):
                self.fade_out_delay_bar()
        else:
            self.gestures_in_a_row = 0
            if self.delay_bar_mode == 'auto':
                self.set_delay_bar_opacity(1.0)

    def reveal_delay_bar(self) -> bool:
        """
        For the delay keys: in 'auto' mode, shows the delay bar if it was hidden, and returns True (so that this key
        press only shows it, without changing the delay).
        """
        if self.delay_bar_mode != 'auto' or not self.delay_bar_hidden():
            return False
        self.gestures_in_a_row = 0
        self.set_delay_bar_opacity(1.0)
        return True

    def fade_out_delay_bar(self):
        self.delay_bar_fade = QVariantAnimation(self)
        self.delay_bar_fade.setDuration(self.DELAY_BAR_FADE_MS)
        self.delay_bar_fade.setStartValue(self.ghost_bar.opacity())
        self.delay_bar_fade.setEndValue(0.0)
        self.delay_bar_fade.valueChanged.connect(self.ghost_bar.setOpacity)
        self.delay_bar_fade.start()

    def width_for(self, duration_ms: float) -> int:
        """
        Width of the spectrogram image (as rendered, i.e., at zoom 1).
        """
        return int(duration_ms * (self.PX_PER_S / 1000))

    def set_zoom(self, zoom: float):
        """
        Sets the horizontal zoom (clamped to MIN_ZOOM-MAX_ZOOM), re-laying out the current file, if any.
        """
        zoom = min(max(zoom, self.MIN_ZOOM), self.MAX_ZOOM)
        if zoom == self.zoom:
            return
        self.zoom = zoom
        if self.spectrogram is not None:
            self.layout_scene()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        window = self.window()
        height = max(self.SPECTROGRAM_HEIGHT, round(self.SPECTROGRAM_FRACTION * window.height())) if window else 0
        if height and height != self.spectrogram_height:
            self.spectrogram_height = height
            if self.spectrogram is not None:
                self.layout_scene()

    def layout_scene(self):
        """
        Lays out the scene for the current zoom and spectrogram height: the scene's size, the spectrogram (the image
        stretched), the bubbles below it, the bars.
        """
        image = self.spectrogram.pixmap()
        timeline_width = round(image.width() * self.zoom)
        self.scene().setSceneRect(-self.SCENE_MARGIN, 0, timeline_width + 2 * self.SCENE_MARGIN,
                                  self.spectrogram_height + ROWS * ROW_HEIGHT)
        self.text_bubble_scene.timeline_width = timeline_width
        self.text_bubble_scene.baseline_y = self.spectrogram_height
        self.spectrogram.setTransform(QTransform.fromScale(timeline_width / image.width(),
                                                           self.spectrogram_height / image.height()))
        for bubble in self.get_annotations():
            bubble.moveToRelativeX()  # (and re-snap, to avoid overlaps at the new scale)
        self.refresh()

    def prefetch_visualisation(self, path: str, duration_ms: float):
        """
        Starts rendering the spectrogram of a file that may be shown next, in the background.
        """
        self.spectrogram_images.prefetch(path, self.width_for(duration_ms), self.SPECTROGRAM_HEIGHT)

    def load_visualisation_for_audio(self, path: str, duration: float):
        """
        Sets up the scene width according to the duration, and passes the path into parselmouth for a spectrogram.
        Spectrograms are cached.
        """
        self.gesture_input.cancel()
        width_px = self.width_for(duration)
        self.text_bubble_scene.duration_ms = duration

        if self.spectrogram is not None:
            self.scene().removeItem(self.spectrogram)
        self.spectrogram = self.spectrogram_images.get_item(path, width_px, self.SPECTROGRAM_HEIGHT)
        self.spectrogram.setPos(0, 0)
        self.spectrogram.setTransformationMode(Qt.TransformationMode.SmoothTransformation)  # (when zoomed)
        self.scene().addItem(self.spectrogram)
        self.layout_scene()

        self.playback_bar.setZValue(1)
        self.ghost_bar.setZValue(1)
        self.cursor_bar.setZValue(2)

        # TODO: The following better handled through a signal? And what if audio not yet ready?
        if not self.audioplayer.is_playing and self.audioplayer.audiostream is not None:
            self.audioplayer.toggle_play_pause()

    def refresh(self):
        """
        To be called every REFRESH_TIME ms, scrolls to current position and updates all vertical bars.
        """
        if not self.spectrogram:
            return

        rect = self.spectrogram_rect()  # (in the scene, i.e., zoomed)

        playback_x = rect.left() + self.frame_to_pix(self.audioplayer.estimate_current_position())
        delayed_x = max(0, playback_x - self.frame_to_pix(self.audioplayer.actual_ghost_delay))

        self.playback_bar.setLine(playback_x, rect.top(), playback_x, rect.bottom())
        self.ghost_bar.setLine(delayed_x, rect.top(), delayed_x, rect.bottom())

        self._is_scrolling_from_code = True
        self.centerOn(QPointF(playback_x, 0))
        self._is_scrolling_from_code = False

        cursor_x = self.mapToScene(self.viewport().mapFromGlobal(QCursor.pos())).x()  # checked AFTER scrolling
        self.cursor_bar.setLine(cursor_x, rect.top(), cursor_x, rect.bottom())
        self.cursor_bar.setVisible(rect.left() <= cursor_x <= rect.right())  # not in the margins beside it

    def keyPressEvent(self, event: QKeyEvent):
        """
        Pass keypresses on to any focused child. Ignore otherwise, in order for the main window to process the
        keypresses instead.
        """
        if any(item.hasFocus() for item in self.scene().items()):
            super().keyPressEvent(event)
        else:
            event.ignore()

    # Next: a bunch of functions to override scrolling behavior, routing it through the audioplayer and self.refresh.
    def is_user_scrolling(self) -> bool:
        """
        Whether a scroll comes from the user (to be routed through the audio player), rather than from code or from
        Qt itself (e.g., while the window is being closed or destroyed).
        """
        return not self._is_scrolling_from_code and not self.closing and self.isVisible()

    def centerOn(self, pos):
        if self.is_user_scrolling():
            self.manualCenterOn(pos)
        else:
            super().centerOn(pos)

    def scrollContentsBy(self, dx, dy):
        if self.is_user_scrolling():
            self.manualScrollContentsBy(dx, dy)
        else:
            super().scrollContentsBy(dx, dy)
            self.viewport().update()

    def manualCenterOn(self, pos):
        self.audioplayer.scrub()
        self.audioplayer.seek_position_absolute(self.pix_to_frame(pos))
        measurements.log('seek', method='center', position=self.audioplayer.position_ms())

    def manualScrollContentsBy(self, dx, dy, method='scroll'):
        x = self.frame_to_pix(self.audioplayer.estimate_current_position()) - dx  # minus because wrt to CONTENT
        self.audioplayer.scrub()
        self.audioplayer.seek_position_absolute(self.pix_to_frame(x))
        measurements.log('seek', method=method, position=self.audioplayer.position_ms())

    def wheelEvent(self, event):
        if event.modifiers() & Qt.KeyboardModifier.ControlModifier:  # zoom (also pinching, on some trackpads)
            self.set_zoom(self.zoom * self.ZOOM_STEP ** (event.angleDelta().y() / 120))
            measurements.log('zoom', zoom=self.zoom)
            if (status_bar := getattr(self.window(), 'statusBar', None)) is not None:
                status_bar().showMessage(f'Zoom: {self.zoom:.2f} ×', 2000)
            event.accept()
            return
        delta = event.angleDelta().y()
        self.manualScrollContentsBy(delta, 0, method='wheel')
        event.accept()

    def scroll_bar_interceptor(self, dx):
        x = self.frame_to_pix(self.audioplayer.estimate_current_position()) + dx
        self.audioplayer.scrub()
        self.audioplayer.set_position(self.pix_to_frame(x))
        measurements.log('seek', method='scrollbar', position=self.audioplayer.position_ms())
    # End of scroll-overriding functions

    # Mouse gestures on the spectrogram, for annotating (handled by self.gesture_input):
    def spectrogram_rect(self):
        return self.spectrogram.sceneBoundingRect() if self.spectrogram is not None else None

    def mousePressEvent(self, event):
        if not self.gesture_input.press(event):
            super().mousePressEvent(event)

    def mouseDoubleClickEvent(self, event):  # (quick successive clicks: just another click)
        if not self.gesture_input.press(event):
            super().mouseDoubleClickEvent(event)

    def mouseMoveEvent(self, event):
        if not self.gesture_input.move(event):
            super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if not self.gesture_input.release(event):
            super().mouseReleaseEvent(event)


    def tab_to_bubble(self, backward: bool = False):
        """
        Focuses the next/previous bubble (see TextBubbleScene.handle_tabbing); if it's out of view, seeks to it
        (the view follows the playback position).
        """
        bubble = self.text_bubble_scene.handle_tabbing(backward)
        if bubble is None:
            return
        visible = self.mapToScene(self.viewport().rect()).boundingRect()
        if not visible.contains(bubble.sceneBoundingRect()):
            self.audioplayer.seek_position_absolute(int(bubble.relative_x * self.audioplayer.n_frames))
            measurements.log('seek', method='tab', position=self.audioplayer.position_ms())

    def get_annotations(self) -> list[TextBubble]:
        return self.scene().list_all_text_bubbles()

    def add_annotations(self, annotations: list[tuple[float, str]]):
        for time_ms, text in annotations:
            self.text_bubble_scene.new_item_relx(time_ms / self.audioplayer.duration_ms, text)

    def remove_all_annotations(self):
        bubbles = self.get_annotations()
        if len(bubbles) > 10 and QMessageBox.question(self, "Confirm Deletion", f"This will remove all {len(bubbles)} annotations for this audio file. Are you sure?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No, QMessageBox.StandardButton.No) == QMessageBox.StandardButton.No:
            return

        measurements.log('remove_all', annotations=[bubble.event_fields() for bubble in bubbles])
        for bubble in bubbles:
            bubble.scene().removeItem(bubble)
        self.record_history()

    # Undo/redo of changes to the annotations: by restoring states (snapshots) of the current file's annotations.
    def annotation_state(self) -> tuple:
        """
        The current annotations as (rel_x, label) pairs, oldest first (so that 'most recent' survives undo/redo).
        """
        return tuple((round(bubble.relative_x, 6), bubble.toPlainText())
                     for bubble in reversed(self.get_annotations()) if bubble.toPlainText())

    def start_history(self, path: str):
        """
        To be called once a file's annotations are shown: continues that file's history, if any.
        """
        state = self.annotation_state()
        if path in self.histories:
            self.histories[path].record(state)  # (normally unchanged)
        else:
            self.histories[path] = History(state)
        self.history = self.histories[path]

    def record_history(self):
        """
        To be called once a change to the annotations is complete (e.g., an edit including any deleting/splitting).
        """
        if self.history is not None:
            self.history.record(self.annotation_state())

    def undo(self):
        self.restore('undo')

    def redo(self):
        self.restore('redo')

    def restore(self, action: str):
        if self.history is None:
            return
        state = self.history.undo() if action == 'undo' else self.history.redo()
        if state is None:
            return
        for bubble in self.get_annotations():
            bubble.scene().removeItem(bubble)
        for rel_x, label in state:
            self.text_bubble_scene.new_item_relx(rel_x, label)
        measurements.log(action, annotations=[(round(rel_x * self.audioplayer.duration_ms), label) for rel_x, label in state])

    def get_last_annotated_frame(self):
        if bubbles := self.get_annotations():
            return self.pix_to_frame(bubbles[0].pos().x())
        return None

    def frame_to_pix(self, pos):
        """
        Converts audio frame to pixel position in the scene.
        """
        pix_per_frame = self.PX_PER_S * self.zoom / self.audioplayer.sample_rate
        return int(pos * pix_per_frame)

    def pix_to_frame(self, pix):
        """
        Converts pixel position in the scene to audio frame.
        """
        pix_per_frame = self.PX_PER_S * self.zoom / self.audioplayer.sample_rate
        return int(pix / pix_per_frame)

    def add_transcription(self, placements: list[tuple[str, float]], label: str, keys: list[str], method: str = 'hotkey'):
        """
        Adds an annotation made with hotkeys or a gesture (keys: the ToDI symbols), as one bubble per part of the
        label, each at its own relative position (placements: (part, rel_x) pairs; see todi.align).
        """
        bubbles = [bubble for part, rel_x in placements for bubble in self.text_bubble_scene.new_item_relx(rel_x, part)]
        self.note_annotation(method)
        measurements.log('add_annotation', method=method, label=label, keys=keys,
                   position=round(placements[0][1] * self.audioplayer.duration_ms), ids=[bubble.id for bubble in bubbles],
                   parts=[bubble.event_fields() for bubble in bubbles])
        self.record_history()
