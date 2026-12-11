"""
The scrolling panel showing the spectrogram, playback position bars and annotation bubbles.
"""
import logging
import time

from PyQt6.QtCore import Qt, QTimer, QPointF
from PyQt6.QtWidgets import QApplication, QGraphicsView, QGraphicsLineItem, QGraphicsPathItem, QMessageBox
from PyQt6.QtGui import QPainter, QKeyEvent, QPen, QColor, QCursor, QPainterPath

from .textbubbles import TextBubbleScene, TextBubble
from . import ui_helpers
from . import events
from . import spectogram
from . import gestures, todi

logger = logging.getLogger('toneswiper')


class TranscriptionPanel(QGraphicsView):
    """
    Completing the PyQt graphics hierarchy of a view, a scene, and the graphic objects it contains, in this case
    text bubbles representing annotations.
    Overrides scrolling behavior; passes keypresses down to the containing TextBubble objects (when focused).
    """

    PX_PER_S = 180
    PADDING = 30  # TODO Not quite what I need... some text bubbles fall off the edge.

    PROGRESS_LINE_PEN = QPen(QColor(255, 255, 255, 150), 3)
    TRANSCRIPTION_LINE_PEN = QPen(QColor(100, 255, 255, 150), 3)
    CURSOR_LINE_PEN = QPen(QColor(255, 255, 0, 150), 1)
    GESTURE_PEN = QPen(QColor(255, 255, 0, 200), 3)

    REFRESH_TIME = 12

    def __init__(self, audioplayer):
        """
        Sets a new TextBubbleScene as its viewed scene, prepares for spectogram and moving
        vertical bars.
        """
        scene = self.text_bubble_scene = TextBubbleScene()
        super().__init__(scene)

        self.setViewportMargins(self.PADDING, 10, self.PADDING, 10)
        self.setRenderHint(QPainter.RenderHint.Antialiasing)

        self.audioplayer = audioplayer
        self.spectogram = None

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

        # Mouse gestures on the spectrogram (see gestures.py):
        self.gesture = None  # the gesture in progress (a dict)
        self.pending_click = None  # a finished single click, which may yet turn out to start a double-click
        self.pending_click_timer = QTimer(self)
        self.pending_click_timer.setSingleShot(True)
        self.pending_click_timer.setInterval(QApplication.styleHints().mouseDoubleClickInterval())
        self.pending_click_timer.timeout.connect(self.commit_pending_click)
        self.gesture_trail = QGraphicsPathItem()
        self.gesture_trail.setPen(self.GESTURE_PEN)
        self.gesture_trail.setZValue(3)
        scene.addItem(self.gesture_trail)

        # To override scrolling behavior:
        self.setHorizontalScrollBar(ui_helpers.InterceptingScrollBar(Qt.Orientation.Horizontal, self, self.scroll_bar_interceptor))
        self._is_scrolling_from_code = False

    def load_visualisation_for_audio(self, path: str, duration: float):
        """
        Sets up the scene width according to the duration, and passes the path into parselmouth for a spectogram.
        Spectograms are cached.
        """
        self.cancel_gestures()
        width_px = int(duration * (self.PX_PER_S / 1000))
        self.scene().setSceneRect(0, 0, width_px, 400)
        self.text_bubble_scene.duration_ms = duration

        if self.spectogram is not None:
            self.scene().removeItem(self.spectogram)
        self.spectogram = spectogram.make_image_cached(path, width_px, 200)
        self.spectogram.setPos(0, 0)
        self.scene().addItem(self.spectogram)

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
        if not self.spectogram:
            return

        rect = self.spectogram.boundingRect()

        playback_x = rect.left() + self.frame_to_pix(self.audioplayer.estimate_current_position())
        delayed_x = max(0, playback_x - self.frame_to_pix(self.audioplayer.actual_ghost_delay))

        self.playback_bar.setLine(playback_x, rect.top(), playback_x, rect.bottom())
        self.ghost_bar.setLine(delayed_x, rect.top(), delayed_x, rect.bottom())

        self._is_scrolling_from_code = True
        self.centerOn(QPointF(playback_x, 0))
        self._is_scrolling_from_code = False

        global_cursor_pos = QCursor.pos()  # checked AFTER scrolling
        local_cursor_pos = self.mapFromGlobal(global_cursor_pos)
        cursor_x = local_cursor_pos.x() - self.mapFromScene(self.sceneRect().left(), 0).x() - self.PADDING
        self.cursor_bar.setLine(cursor_x, rect.top(), cursor_x, rect.bottom())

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
    def centerOn(self, pos):
        if self._is_scrolling_from_code:
            super().centerOn(pos)
        else:
            self.manualCenterOn(pos)

    def scrollContentsBy(self, dx, dy):
        if self._is_scrolling_from_code:
            super().scrollContentsBy(dx, dy)
            self.viewport().update()
        else:
            self.manualScrollContentsBy(dx, dy)

    def manualCenterOn(self, pos):
        self.audioplayer.scrub()
        self.audioplayer.seek_position_absolute(self.pix_to_frame(pos))
        events.log('seek', method='center', position=self.audioplayer.position_ms())

    def manualScrollContentsBy(self, dx, dy, method='scroll'):
        x = self.frame_to_pix(self.audioplayer.estimate_current_position()) - dx  # minus because wrt to CONTENT
        self.audioplayer.scrub()
        self.audioplayer.seek_position_absolute(self.pix_to_frame(x))
        events.log('seek', method=method, position=self.audioplayer.position_ms())

    def wheelEvent(self, event):
        # if event.modifiers() & Qt.KeyboardModifier.ControlModifier:  # TODO maybe for zoom?
        delta = event.angleDelta().y()
        self.manualScrollContentsBy(delta, 0, method='wheel')
        event.accept()

    def scroll_bar_interceptor(self, dx):
        x = self.frame_to_pix(self.audioplayer.estimate_current_position()) + dx
        self.audioplayer.scrub()
        self.audioplayer.set_position(self.pix_to_frame(x))
        events.log('seek', method='scrollbar', position=self.audioplayer.position_ms())
    # End of scroll-overriding functions

    # Mouse gestures on the spectrogram, for annotating (see gestures.py):
    def spectrogram_rect(self):
        return self.spectogram.sceneBoundingRect() if self.spectogram is not None else None

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton and self.start_gesture(event, double=False):
            return
        super().mousePressEvent(event)

    def mouseDoubleClickEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton and self.start_gesture(event, double=True):
            return
        super().mouseDoubleClickEvent(event)

    def start_gesture(self, event, double: bool) -> bool:
        """
        Starts a gesture if the press is on the spectrogram (returns whether it did).
        """
        scene_pos = self.mapToScene(event.position().toPoint())
        rect = self.spectrogram_rect()
        if rect is None or not rect.contains(scene_pos):
            return False
        if focus_item := self.scene().focusItem():
            focus_item.clearFocus()  # finishes editing a bubble, if any
        rel_x = (scene_pos.x() - rect.left()) / rect.width()
        if double and self.pending_click is not None:
            rel_x = self.pending_click['rel_x']  # where the double-click started
            self.pending_click_timer.stop()
            self.pending_click = None
        else:
            self.commit_pending_click()
        self.gesture = {'rel_x': rel_x, 'double': double, 'origin': event.position(), 'pressed_at': time.monotonic(),
                        'moved_at': None, 'points': [self.gesture_point(event)]}
        trail = QPainterPath(scene_pos)
        self.gesture_trail.setPath(trail)
        event.accept()
        return True

    def gesture_point(self, event) -> tuple[float, float]:
        """
        Horizontally in the viewport (unaffected by auto-scrolling); vertically relative to the spectrogram's top.
        """
        scene_y = self.mapToScene(event.position().toPoint()).y()
        return event.position().x(), scene_y - self.spectrogram_rect().top()

    def mouseMoveEvent(self, event):
        if self.gesture is None:
            return super().mouseMoveEvent(event)
        self.gesture['points'].append(self.gesture_point(event))
        if self.gesture['moved_at'] is None and (event.position() - self.gesture['origin']).manhattanLength() > gestures.HOLD_RADIUS_PX:
            self.gesture['moved_at'] = time.monotonic()
        trail = self.gesture_trail.path()
        trail.lineTo(self.mapToScene(event.position().toPoint()))
        self.gesture_trail.setPath(trail)

    def mouseReleaseEvent(self, event):
        if self.gesture is None or event.button() != Qt.MouseButton.LeftButton:
            return super().mouseReleaseEvent(event)
        gesture, self.gesture = self.gesture, None
        self.gesture_trail.setPath(QPainterPath())
        gesture['points'].append(self.gesture_point(event))
        still_until = gesture['moved_at'] or time.monotonic()
        gesture['held'] = (still_until - gesture['pressed_at']) * 1000 >= gestures.HOLD_MS
        gesture['modifiers'] = event.modifiers()
        if gesture['moved_at'] is None and not gesture['double'] and not gesture['held']:
            self.pending_click = gesture  # wait: may be the first half of a double-click
            self.pending_click_timer.start()
        else:
            self.finish_gesture(gesture)

    def commit_pending_click(self):
        if self.pending_click is not None:
            gesture, self.pending_click = self.pending_click, None
            self.finish_gesture(gesture)

    def cancel_gestures(self):
        self.gesture = self.pending_click = None
        self.pending_click_timer.stop()
        self.gesture_trail.setPath(QPainterPath())

    def finish_gesture(self, gesture: dict):
        """
        Turns a completed gesture into an annotation (if it corresponds to one).
        """
        symbols = gestures.gesture_symbols(gesture['points'], self.spectrogram_rect().height(),
                                           gesture['double'], gesture['held'])
        if symbols is None:
            logger.warning('Not a valid gesture (see the help, F1).')
            events.log('invalid_gesture', double=gesture['double'], held=gesture['held'],
                       path=[(round(x), round(y)) for x, y in gesture['points']])
            return
        if gesture['modifiers'] & Qt.KeyboardModifier.ControlModifier:
            symbols.append('!')
        if gesture['modifiers'] & Qt.KeyboardModifier.ShiftModifier:
            symbols.append('?')
        try:
            label = todi.transcribe(symbols)
        except ValueError as e:  # shouldn't happen, given gestures.gesture_symbols
            logger.warning(f'{e} (gesture)')
            return
        self.add_transcription(gesture['rel_x'], label, symbols, method='gesture')
    # End of gesture functions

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

        events.log('remove_all', annotations=[bubble.event_fields() for bubble in bubbles])
        for bubble in bubbles:
            bubble.scene().removeItem(bubble)

    def remove_last_annotation(self):
        """
        Removes the most recently created annotation.
        """
        bubbles = self.get_annotations()
        if bubbles:
            last_bubble = bubbles.pop(0)
            events.log('undo', **last_bubble.event_fields())
            last_bubble.scene().removeItem(last_bubble)

    def get_last_annotated_frame(self):
        if bubbles := self.get_annotations():
            return self.pix_to_frame(bubbles[0].pos().x())
        return None

    def frame_to_pix(self, pos):
        """
        Converts audio frame to pixel position in the scene.
        """
        pix_per_frame = self.PX_PER_S / self.audioplayer.sample_rate
        return int(pos * pix_per_frame)

    def pix_to_frame(self, pix):
        """
        Converts pixel position in the scene to audio frame.
        """
        pix_per_frame = self.PX_PER_S / self.audioplayer.sample_rate
        return int(pix / pix_per_frame)

    def add_transcription(self, rel_x: float, text: str, keys: list[str], method: str = 'hotkey'):
        """
        Adds an annotation made with hotkeys or a gesture (keys: the ToDI symbols), at relative position rel_x.
        """
        bubbles = self.text_bubble_scene.new_item_relx(rel_x, text)
        events.log('add_annotation', method=method, label=text, keys=keys,
                    position=round(rel_x * self.audioplayer.duration_ms), ids=[bubble.id for bubble in bubbles])
