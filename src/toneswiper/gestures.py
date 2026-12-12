"""
Mouse gestures on the spectrogram (left button), as an alternative to the hotkeys: what they mean (gesture_symbols,
free of Qt), and recording/drawing them from mouse events (GestureInput). Only these gestures (no combining):

- Click high/low (upper/lower half): H*/L*.
- Drag up/down: L*H/H*L; low-high-low: L*HL; high-low-high: H*LH.
- Click high, hold, then drag down a bit: H*!H (vocative chant).
- Drag right, at high/middle/low height: H%/%/L% (right boundaries).
- Drag left, at high/low height: %H/%L (left boundaries).
- Ctrl for downstep, Shift for uncertain (as with the hotkeys).

Each gesture results in the symbols of the corresponding hotkeys (see todi.py), hence the same labels.
The time of the annotation is where the gesture starts (horizontally), regardless of the playback position.
Points are (x, y) in pixels, y relative to the top of the spectrogram (growing downward).
"""
import logging
import statistics
import time

from PyQt6.QtCore import Qt, QObject, QTimer, QPointF, QVariantAnimation
from PyQt6.QtWidgets import QGraphicsPathItem, QGraphicsEllipseItem
from PyQt6.QtGui import QPen, QColor, QPainterPath, QBrush

from . import events, scheme
from .gui.textbubbles import TRACE_COLORS

logger = logging.getLogger('toneswiper')

HOLD_MS = 400  # not moving for this long after pressing counts as holding
HOLD_RADIUS_PX = 4  # moving less than this doesn't count as moving (for holding)
MIN_VERTICAL_FRACTION = .1  # of the spectrogram's height: smaller vertical movements don't count as up/down
MIN_HORIZONTAL_PX = 30  # for a horizontal drag (boundaries)
HORIZONTAL_RATIO = 2  # a horizontal drag moves at least this much more horizontally than vertically
ZIGZAG_FRACTION = .05  # of the spectrogram's height: a horizontal drag may not go up and down by more than this
CHANT_MAX_FRACTION = .3  # of the spectrogram's height: holding then dragging down further is just H*L


def vertical_directions(ys: list[float], threshold: float) -> list[str]:
    """
    The sequence of vertical directions ('up', 'down') of a path, ignoring movements smaller than threshold.
    """
    directions = []
    extreme = ys[0]  # the start, or the furthest point reached in the current direction
    for y in ys[1:]:
        current = directions[-1] if directions else None
        if current == 'up' and y < extreme or current == 'down' and y > extreme:
            extreme = y  # further in the same direction
        elif current != 'up' and y <= extreme - threshold:
            directions.append('up')
            extreme = y
        elif current != 'down' and y >= extreme + threshold:
            directions.append('down')
            extreme = y
    return directions


def height_tone(y: float, height: float) -> str:
    return 'H' if y < height / 2 else 'L'


def tones(ys: list[float], height: float) -> list[str]:
    """
    Tone symbols of a path: a single tone by height if it doesn't move (much) vertically, otherwise a tone at
    the start and one after each (change of) direction.
    """
    directions = vertical_directions(ys, MIN_VERTICAL_FRACTION * height)
    if not directions:
        return [height_tone(ys[0], height)]
    return ['L' if directions[0] == 'up' else 'H'] + ['H' if d == 'up' else 'L' for d in directions]


def level(ys: list[float], height: float) -> str | None:
    """
    'H' or 'L' if (most of) the path is in the upper or lower third of the spectrogram, None if in the middle.
    """
    y = statistics.median(ys)
    return 'H' if y < height / 3 else 'L' if y > 2 * height / 3 else None


def gesture_symbols(points: list[tuple[float, float]], height: float, held: bool) -> list[str] | None:
    """
    The symbols (as in todi.py, excluding the modifiers '!' and '?') for a gesture, or None if it isn't one.
    points: the path of the pointer; height: of the spectrogram; held: whether the pointer was held still after
    pressing.
    """
    xs, ys = [x for x, _ in points], [y for _, y in points]
    dx = xs[-1] - xs[0]
    if abs(dx) >= MIN_HORIZONTAL_PX and abs(dx) >= HORIZONTAL_RATIO * (max(ys) - min(ys)):  # boundaries
        if len(vertical_directions(ys, ZIGZAG_FRACTION * height)) > 1:  # a squiggle, not a straight(ish) line
            return None
        tone = level(ys, height)
        if dx > 0:
            return [tone, '>'] if tone else ['>']  # H%, L%, %
        return ['<', tone] if tone else None  # %H, %L (no left %)

    path = ''.join(tones(ys, height))
    if held and path == 'HL' and ys[0] < height / 2 and max(ys) - ys[0] < CHANT_MAX_FRACTION * height:
        return ['H', '\\']  # H*!H
    if path in ('H', 'L', 'LH', 'HL', 'LHL', 'HLH'):
        return list(path)
    return None


HELP = [  # for the help text: (gesture, [(variant, symbols)]), the labels coming from the scheme in use
    ('Click', [('high (upper half)', ['H']), ('low (lower half)', ['L'])]),
    ('Drag', [('up', ['L', 'H']), ('down', ['H', 'L']), ('low-high-low', ['L', 'H', 'L']),
              ('high-low-high', ['H', 'L', 'H'])]),
    ('Click high and hold', [('then drag down a bit', ['H', '\\'])]),
    ('Drag right', [('high (upper third)', ['H', '>']), ('middle', ['>']), ('low (lower third)', ['L', '>'])]),
    ('Drag left', [('high', ['<', 'H']), ('low', ['<', 'L'])]),
]


def help_html(transcribe) -> str:
    """
    The help text about gestures, with the labels that the given transcribe function (of the scheme in use) gives;
    gestures without a valid label in that scheme are left out.
    """
    items = []
    for gesture, variants in HELP:
        described = []
        for variant, symbols in variants:
            try:
                described.append(f'{variant}: {transcribe(symbols)}')
            except ValueError:
                continue
        if described:
            items.append(f'<li><b>{gesture}</b> ' + '; '.join(described) + '.')
    return ('<h2>🖱 Mouse gestures on the spectrogram</h2>'
            '<ul>'
            '<li>Annotations are placed where a gesture starts (horizontally).'
            + ''.join(items) +
            '<li>Hold <b>Control</b> or <b>Shift</b> as with the hotkeys (e.g., downstep, uncertain).'
            '</ul>')


class GestureInput(QObject):
    """
    Handles the mouse events that the view (TranscriptionPanel) passes on; the view provides mapToScene(), scene(),
    spectrogram_rect() and add_transcription().
    """

    COLORS = TRACE_COLORS  # by the scheme's category of the resulting label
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
        self.hold_timer.setInterval(HOLD_MS + 10)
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
        if gesture['moved_at'] is None and (event.position() - gesture['origin']).manhattanLength() > HOLD_RADIUS_PX:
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
        return (still_until - gesture['pressed_at']) * 1000 >= HOLD_MS

    def label(self, gesture: dict) -> tuple[list[str], str] | None:
        """
        The symbols and label that a (possibly unfinished) gesture results in, or None.
        """
        held = gesture['held'] if 'held' in gesture else self.is_held(gesture)
        symbols = gesture_symbols(gesture['points'], self.view.spectrogram_rect().height(), held)
        if symbols is None:
            return None
        modifiers = gesture.get('modifiers', Qt.KeyboardModifier.NoModifier)
        if modifiers & Qt.KeyboardModifier.ControlModifier:
            symbols.append('!')
        if modifiers & Qt.KeyboardModifier.ShiftModifier:
            symbols.append('?')
        try:
            return symbols, scheme.current.transcribe(symbols)
        except ValueError:  # shouldn't happen, given gesture_symbols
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
