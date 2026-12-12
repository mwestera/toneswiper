"""
Mouse input for gestures on the spectrogram (see gestures.py for what they mean): recording a gesture from mouse
events, drawing it (a colored trace, or a dot for a click, which then fades out), and turning it into an annotation.
"""
import logging
import time

from PyQt6.QtCore import Qt, QObject, QTimer, QPointF, QVariantAnimation
from PyQt6.QtWidgets import QGraphicsPathItem, QGraphicsEllipseItem
from PyQt6.QtGui import QPen, QColor, QPainterPath, QBrush

from . import colors, events, gestures, scheme

logger = logging.getLogger('toneswiper')


class GestureInput(QObject):
    """
    Handles the mouse events that the view (TranscriptionPanel) passes on; the view provides mapToScene(), scene(),
    spectrogram_rect() and add_transcription().
    """

    COLORS = colors.TRACE_COLORS  # by the scheme's category of the resulting label
    ALPHA = 200
    WIDTH = 4
    DOT_RADIUS = 6
    FADE_MS = 1200

    def __init__(self, view):
        super().__init__(view)
        self.view = view
        self.gesture = None  # the gesture in progress (a dict)
        self.hold_timer = QTimer(self)  # to update the gesture's color once it counts as held
        self.hold_timer.setSingleShot(True)
        self.hold_timer.setInterval(gestures.HOLD_MS + 10)
        self.hold_timer.timeout.connect(lambda: self.gesture and self.update_color(self.gesture))
        self.fades = []  # running fade-out animations of finished gestures' traces

    def on_spectrogram(self, scene_pos: QPointF) -> bool:
        rect = self.view.spectrogram_rect()
        return rect is not None and rect.contains(scene_pos)

    def press(self, event) -> bool:
        """
        Starts a gesture if the left button is pressed on the spectrogram (returns whether it did).
        A gesture is drawn as a trace (or a dot, if not moving), colored by what it would result in.
        """
        scene_pos = self.view.mapToScene(event.position().toPoint())
        if event.button() != Qt.MouseButton.LeftButton or not self.on_spectrogram(scene_pos):
            return False
        if focus_item := self.view.scene().focusItem():
            focus_item.clearFocus()  # finishes editing a bubble, if any
        if self.gesture is not None:  # (shouldn't happen)
            self.remove_items(self.gesture)
        rect = self.view.spectrogram_rect()

        trace = QGraphicsPathItem()
        trace.setPath(QPainterPath(scene_pos))
        r = self.DOT_RADIUS
        dot = QGraphicsEllipseItem(scene_pos.x() - r, scene_pos.y() - r, 2 * r, 2 * r)
        dot.setPen(QPen(Qt.PenStyle.NoPen))
        for item in (trace, dot):
            item.setZValue(3)
            self.view.scene().addItem(item)

        self.gesture = {'rel_x': (scene_pos.x() - rect.left()) / rect.width(), 'origin': event.position(),
                        'pressed_at': time.monotonic(), 'moved_at': None, 'points': [self.point(event)],
                        'trace': trace, 'dot': dot}
        self.update_color(self.gesture)
        self.hold_timer.start()
        event.accept()
        return True

    def point(self, event) -> tuple[float, float]:
        """
        Horizontally in the viewport (unaffected by auto-scrolling); vertically relative to the spectrogram's top.
        """
        scene_y = self.view.mapToScene(event.position().toPoint()).y()
        return event.position().x(), scene_y - self.view.spectrogram_rect().top()

    def move(self, event) -> bool:
        """
        Extends the gesture in progress, if any (returns whether there was one).
        """
        gesture = self.gesture
        if gesture is None:
            return False
        gesture['points'].append(self.point(event))
        if gesture['moved_at'] is None and (event.position() - gesture['origin']).manhattanLength() > gestures.HOLD_RADIUS_PX:
            gesture['moved_at'] = time.monotonic()
            gesture['dot'].hide()
        trace = gesture['trace'].path()
        trace.lineTo(self.view.mapToScene(event.position().toPoint()))
        gesture['trace'].setPath(trace)
        self.update_color(gesture)
        return True

    def release(self, event) -> bool:
        """
        Completes the gesture in progress, if any (returns whether there was one).
        """
        if self.gesture is None or event.button() != Qt.MouseButton.LeftButton:
            return False
        gesture, self.gesture = self.gesture, None
        self.hold_timer.stop()
        gesture['points'].append(self.point(event))
        gesture['held'] = self.is_held(gesture)
        gesture['modifiers'] = event.modifiers()
        self.finish(gesture)
        return True

    def is_held(self, gesture: dict) -> bool:
        still_until = gesture['moved_at'] or time.monotonic()
        return (still_until - gesture['pressed_at']) * 1000 >= gestures.HOLD_MS

    def label(self, gesture: dict) -> tuple[list[str], str] | None:
        """
        The symbols and label that a (possibly unfinished) gesture results in, or None.
        """
        held = gesture['held'] if 'held' in gesture else self.is_held(gesture)
        symbols = gestures.gesture_symbols(gesture['points'], self.view.spectrogram_rect().height(), held)
        if symbols is None:
            return None
        modifiers = gesture.get('modifiers', Qt.KeyboardModifier.NoModifier)
        if modifiers & Qt.KeyboardModifier.ControlModifier:
            symbols.append('!')
        if modifiers & Qt.KeyboardModifier.ShiftModifier:
            symbols.append('?')
        try:
            return symbols, scheme.current.transcribe(symbols)
        except ValueError:  # shouldn't happen, given gestures.gesture_symbols
            return None

    def update_color(self, gesture: dict):
        result = self.label(gesture)
        color = QColor(self.COLORS[scheme.current.category(result[1]) if result else None])
        color.setAlpha(self.ALPHA)
        pen = QPen(color, self.WIDTH)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
        gesture['trace'].setPen(pen)
        gesture['dot'].setBrush(QBrush(color))

    def cancel(self):
        if self.gesture is not None:
            self.remove_items(self.gesture)
        self.gesture = None
        self.hold_timer.stop()

    def remove_items(self, gesture: dict):
        for item in (gesture['trace'], gesture['dot']):
            if item.scene() is not None:
                item.scene().removeItem(item)

    def fade_out(self, gesture: dict):
        """
        Lets the gesture's trace (or dot) fade out, then removes it.
        """
        animation = QVariantAnimation(self)
        animation.setDuration(self.FADE_MS)
        animation.setStartValue(1.0)
        animation.setEndValue(0.0)
        for item in (gesture['trace'], gesture['dot']):
            animation.valueChanged.connect(item.setOpacity)

        def finished():
            self.remove_items(gesture)
            self.fades.remove(animation)
        animation.finished.connect(finished)
        self.fades.append(animation)
        animation.start()

    def finish(self, gesture: dict):
        """
        Turns a completed gesture into an annotation (if it corresponds to one).
        """
        self.update_color(gesture)
        self.fade_out(gesture)
        result = self.label(gesture)
        if result is None:
            logger.warning('Not a valid gesture (see the help, F1).')
            events.log('invalid_gesture', held=gesture['held'], path=[(round(x), round(y)) for x, y in gesture['points']])
            return
        symbols, label = result
        self.view.add_transcription([(part, gesture['rel_x']) for part in label.split()], label, symbols, method='gesture')
