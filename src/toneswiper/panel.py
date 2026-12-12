"""
The scrolling panel showing the spectrogram, playback position bars and annotation bubbles.
"""
import logging
import time

from PyQt6.QtCore import Qt, QTimer, QPointF, QVariantAnimation
from PyQt6.QtWidgets import QApplication, QGraphicsView, QGraphicsLineItem, QGraphicsPathItem, QGraphicsEllipseItem, QMessageBox
from PyQt6.QtGui import QPainter, QKeyEvent, QPen, QColor, QCursor, QPainterPath, QBrush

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
    PADDING = 30
    SCENE_MARGIN = 80  # beyond the start and end of the audio, so that bubbles there aren't cut off

    PROGRESS_LINE_PEN = QPen(QColor(255, 255, 255, 150), 3)
    TRANSCRIPTION_LINE_PEN = QPen(QColor(100, 255, 255, 150), 3)
    CURSOR_LINE_PEN = QPen(QColor(255, 255, 0, 150), 1)
    GESTURE_COLORS = ui_helpers.TRACE_COLORS  # by todi.category of the resulting label
    GESTURE_ALPHA = 200
    GESTURE_WIDTH = 4
    GESTURE_DOT_RADIUS = 6
    GESTURE_FADE_MS = 1200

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
        self.hold_timer = QTimer(self)  # to update the gesture's color once it counts as held
        self.hold_timer.setSingleShot(True)
        self.hold_timer.setInterval(gestures.HOLD_MS + 10)
        self.hold_timer.timeout.connect(lambda: self.gesture and self.update_gesture_color(self.gesture))
        self.fades = []  # running fade-out animations of finished gestures' traces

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
        self.scene().setSceneRect(-self.SCENE_MARGIN, 0, width_px + 2 * self.SCENE_MARGIN, 400)
        self.text_bubble_scene.timeline_width = width_px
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

        cursor_x = self.mapToScene(self.viewport().mapFromGlobal(QCursor.pos())).x()  # checked AFTER scrolling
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

    GESTURE_BUTTONS = {Qt.MouseButton.LeftButton: 'left', Qt.MouseButton.RightButton: 'right'}

    def mousePressEvent(self, event):
        if event.button() in self.GESTURE_BUTTONS and self.start_gesture(event, double=False):
            return
        super().mousePressEvent(event)

    def mouseDoubleClickEvent(self, event):
        if event.button() in self.GESTURE_BUTTONS and self.start_gesture(event, double=True):
            return
        super().mouseDoubleClickEvent(event)

    def contextMenuEvent(self, event):
        rect = self.spectrogram_rect()
        if rect is not None and rect.contains(self.mapToScene(event.pos())):
            event.accept()  # right clicks on the spectrogram are for gestures
            return
        super().contextMenuEvent(event)

    def start_gesture(self, event, double: bool) -> bool:
        """
        Starts a gesture if the press is on the spectrogram (returns whether it did).
        A gesture is drawn as a trace (or a dot, if not moving), colored by what it would result in.
        """
        scene_pos = self.mapToScene(event.position().toPoint())
        rect = self.spectrogram_rect()
        if rect is None or not rect.contains(scene_pos):
            return False
        if focus_item := self.scene().focusItem():
            focus_item.clearFocus()  # finishes editing a bubble, if any
        if self.gesture is not None:  # e.g., the other button pressed during a gesture: cancel that gesture
            self.remove_gesture_items(self.gesture)
        rel_x = (scene_pos.x() - rect.left()) / rect.width()
        button = self.GESTURE_BUTTONS[event.button()]
        if double and self.pending_click is not None and self.pending_click['button'] == button:
            rel_x = self.pending_click['rel_x']  # where the double-click started
            self.pending_click_timer.stop()
            self.remove_gesture_items(self.pending_click)
            self.pending_click = None
        else:
            self.commit_pending_click()

        trace = QGraphicsPathItem()
        trace.setPath(QPainterPath(scene_pos))
        r = self.GESTURE_DOT_RADIUS
        dot = QGraphicsEllipseItem(scene_pos.x() - r, scene_pos.y() - r, 2 * r, 2 * r)
        dot.setPen(QPen(Qt.PenStyle.NoPen))
        for item in (trace, dot):
            item.setZValue(3)
            self.scene().addItem(item)

        self.gesture = {'rel_x': rel_x, 'button': button, 'double': double, 'origin': event.position(), 'pressed_at': time.monotonic(),
                        'moved_at': None, 'points': [self.gesture_point(event)], 'trace': trace, 'dot': dot}
        self.update_gesture_color(self.gesture)
        self.hold_timer.start()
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
        gesture = self.gesture
        gesture['points'].append(self.gesture_point(event))
        if gesture['moved_at'] is None and (event.position() - gesture['origin']).manhattanLength() > gestures.HOLD_RADIUS_PX:
            gesture['moved_at'] = time.monotonic()
            gesture['dot'].hide()
        trace = gesture['trace'].path()
        trace.lineTo(self.mapToScene(event.position().toPoint()))
        gesture['trace'].setPath(trace)
        self.update_gesture_color(gesture)

    def mouseReleaseEvent(self, event):
        if self.gesture is None or self.GESTURE_BUTTONS.get(event.button()) != self.gesture['button']:
            return super().mouseReleaseEvent(event)
        gesture, self.gesture = self.gesture, None
        self.hold_timer.stop()
        gesture['points'].append(self.gesture_point(event))
        rect = self.spectrogram_rect()
        end_x = min(max(self.mapToScene(event.position().toPoint()).x(), rect.left()), rect.right())
        gesture['end_rel_x'] = (end_x - rect.left()) / rect.width()
        gesture['held'] = self.is_held(gesture)
        gesture['modifiers'] = event.modifiers()
        if gesture['moved_at'] is None and not gesture['double'] and not gesture['held']:
            self.pending_click = gesture  # wait: may be the first half of a double-click
            self.pending_click_timer.start()
        else:
            self.finish_gesture(gesture)

    def is_held(self, gesture: dict) -> bool:
        still_until = gesture['moved_at'] or time.monotonic()
        return (still_until - gesture['pressed_at']) * 1000 >= gestures.HOLD_MS

    def gesture_label(self, gesture: dict) -> tuple[list[str], str] | None:
        """
        The symbols and label that a (possibly unfinished) gesture results in, or None.
        """
        held = gesture['held'] if 'held' in gesture else self.is_held(gesture)
        symbols = gestures.gesture_symbols(gesture['points'], self.spectrogram_rect().height(), gesture['double'], held,
                                           gesture['button'])
        if symbols is None:
            return None
        modifiers = gesture.get('modifiers', Qt.KeyboardModifier.NoModifier)
        if modifiers & Qt.KeyboardModifier.ControlModifier:
            symbols.append('!')
        if modifiers & Qt.KeyboardModifier.ShiftModifier:
            symbols.append('?')
        try:
            return symbols, todi.transcribe(symbols)
        except ValueError:  # shouldn't happen, given gestures.gesture_symbols
            return None

    def update_gesture_color(self, gesture: dict):
        result = self.gesture_label(gesture)
        color = QColor(self.GESTURE_COLORS[todi.category(result[1]) if result else None])
        color.setAlpha(self.GESTURE_ALPHA)
        pen = QPen(color, self.GESTURE_WIDTH)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
        gesture['trace'].setPen(pen)
        gesture['dot'].setBrush(QBrush(color))

    def commit_pending_click(self):
        if self.pending_click is not None:
            gesture, self.pending_click = self.pending_click, None
            self.finish_gesture(gesture)

    def cancel_gestures(self):
        for gesture in (self.gesture, self.pending_click):
            if gesture is not None:
                self.remove_gesture_items(gesture)
        self.gesture = self.pending_click = None
        self.pending_click_timer.stop()
        self.hold_timer.stop()

    def remove_gesture_items(self, gesture: dict):
        for item in (gesture['trace'], gesture['dot']):
            if item.scene() is not None:
                item.scene().removeItem(item)

    def fade_out(self, gesture: dict):
        """
        Lets the gesture's trace (or dot) fade out, then removes it.
        """
        animation = QVariantAnimation(self)
        animation.setDuration(self.GESTURE_FADE_MS)
        animation.setStartValue(1.0)
        animation.setEndValue(0.0)
        for item in (gesture['trace'], gesture['dot']):
            animation.valueChanged.connect(item.setOpacity)

        def finished():
            self.remove_gesture_items(gesture)
            self.fades.remove(animation)
        animation.finished.connect(finished)
        self.fades.append(animation)
        animation.start()

    def finish_gesture(self, gesture: dict):
        """
        Turns a completed gesture into an annotation (if it corresponds to one).
        """
        self.update_gesture_color(gesture)
        self.fade_out(gesture)
        result = self.gesture_label(gesture)
        if result is None:
            logger.warning('Not a valid gesture (see the help, F1).')
            events.log('invalid_gesture', button=gesture['button'], double=gesture['double'], held=gesture['held'],
                       path=[(round(x), round(y)) for x, y in gesture['points']])
            return
        symbols, label = result
        parts = label.split()  # H*L H%: the boundary where the drag ends
        placements = [(part, gesture['end_rel_x'] if len(parts) > 1 and todi.category(part) == 'right_boundary'
                       else gesture['rel_x']) for part in parts]
        self.add_transcription(placements, label, symbols, method='gesture')
    # End of gesture functions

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
            events.log('seek', method='tab', position=self.audioplayer.position_ms())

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

    def add_transcription(self, placements: list[tuple[str, float]], label: str, keys: list[str], method: str = 'hotkey'):
        """
        Adds an annotation made with hotkeys or a gesture (keys: the ToDI symbols), as one bubble per part of the
        label, each at its own relative position (placements: (part, rel_x) pairs; see todi.align).
        """
        bubbles = [bubble for part, rel_x in placements for bubble in self.text_bubble_scene.new_item_relx(rel_x, part)]
        events.log('add_annotation', method=method, label=label, keys=keys,
                   position=round(placements[0][1] * self.audioplayer.duration_ms), ids=[bubble.id for bubble in bubbles],
                   parts=[bubble.event_fields() for bubble in bubbles])
