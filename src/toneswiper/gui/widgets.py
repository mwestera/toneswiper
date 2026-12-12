"""
Smaller widgets and Qt glue: the help window, tab handling, the scrollbar that controls playback, message and
exception hooks.
"""
import sys
import logging
import traceback

from PyQt6.QtCore import Qt, QObject, QEvent
from PyQt6.QtWidgets import QApplication, QScrollBar, QStyleOptionSlider, QStyle, QWidget, QVBoxLayout, QLabel

from .. import scheme, measurements
from . import gestures

logger = logging.getLogger('toneswiper')


class TabInterceptor(QObject):
    """
    Apparently tabs are handled by the main window, and passed down for certain default behaviors.
    Overriding these will make tab/shift-tab more friendly.
    """

    def __init__(self, tab_handler):
        """
        Argument tab_handler is any function taking only a boolean as argument, to differentiate
        between tab and shift-tab.

        Specifically, this was meant to be used with TextBubbleScene.handleTabbing.
        """
        self.tab_handler = tab_handler
        super().__init__()

    def eventFilter(self, obj, event) -> bool:
        """
        Called for any event; in case of tab/shift-tab, applies the tab_handler;
        otherwise returns False (meaning event is passed through)
        """
        if event.type() == QEvent.Type.KeyPress and event.key() in (
            Qt.Key.Key_Tab, Qt.Key.Key_Backtab
        ):
            self.tab_handler(event.key() == Qt.Key.Key_Backtab)
            return True
        return False

def custom_message_handler(msg_type, context, message):
    if "QFFmpeg::Demuxer::unnamed" in message:
        return
    if "QFFmpeg::StreamDecoder::unnamed" in message:
        return
    if "QFFmpeg::AudioRenderer::unnamed" in message:
        return
    if "Using Qt multimedia" in message:
        return
    print(message)


class InterceptingScrollBar(QScrollBar):
    """
    Intercepts mousepresses on the scrollbar side buttons and forwards the delta to a custom function provided
    at construction. In this case, this is used to have the scrollbar control the audioplayer directly,
    which in turn controls the actual view scroll.
    """

    def __init__(self, orientation, parent=None, interceptor=None):
        """
        The interceptor is any function that takes the scroll delta (integer) as argument.
        """
        super().__init__(orientation, parent)
        self.interceptor = interceptor
        self._custom_step = 500

    def mousePressEvent(self, event):
        """
        Overrides QScrollBar's own mousePressEvent to call self.interceptor instead.
        Other events are passed on.
        """
        opt = QStyleOptionSlider()
        self.initStyleOption(opt)
        control = self.style().hitTestComplexControl(QStyle.ComplexControl.CC_ScrollBar, opt, event.position().toPoint(), self)
        if control == QStyle.SubControl.SC_ScrollBarAddLine:
            self.interceptor(+self._custom_step)
            return
        elif control == QStyle.SubControl.SC_ScrollBarSubLine:
            self.interceptor(-self._custom_step)
            return
        super().mousePressEvent(event)


def exception_hook(exc_type, exc_value, exc_traceback):
    """
    Makes sure QApplication is properly quit (thus saving annotations).
    """
    if issubclass(exc_type, KeyboardInterrupt):
        sys.__excepthook__(exc_type, exc_value, exc_traceback)
        return

    print("⚠️ Something went wrong:\n")
    traceback.print_exception(exc_type, exc_value, exc_traceback)

    print("\nQuitting ToneSwiper. Your annotations have been saved, if you so requested.")
    QApplication.quit()


class HelpOverlay(QWidget):
    """
    Defines an pop-up window with help about the keyboard controls.
    """

    text = ("<h2>Welcome to ToneSwiper!</h2>"
             "<h2>🖥 From the command-line</h2>"
             "<ul>"
             "<li>The command <code>toneswiper</code> plus one or more audio files (e.g., .wav) starts the application."
             "<li>To <b>save</b> your annotations, run it with <code>--json</code> or <code>--textgrid</code> "
             "(or choose a save target via the ⚙ button, top right)."
             "<li>Do <code>toneswiper --help</code> for more detail about command-line options."
             "</ul>"
             "{scheme_help}{gesture_help}"
             "<h2>📻 Navigation and audio commands</h2>"
             "<ul>"
             "<li>F1: Show/hide this help (Escape also hides it)"
             "<li>Alt+F4: Quit (<b>will auto-save</b>)"
             "<li>PageUp/PageDown (also Alt+⬅/➡): Next/previous sound file"
             "<li>Home: Go to start of current sound file."
             "<li>End: Toggles between position of last annotation and end of current sound file."
             "<li>Space: Play/pause current sound file"
             "<li>Angle brackets (&gt; &lt;); also mousewheel 🖱: Fastforward/backward"
             "<li>Ctrl+mousewheel 🖱: Zoom in/out (horizontally)"
             "<li>Square brackets (], [): decrease/increase delay between audio and annotation timing."
             "<li>Ctrl+square brackets (], [): increase/decrease seek step size."
             "<li>Plus/minus (+, -): increase/decrease playback speed"
             "<li>Playback speed, delay, seek step and zoom are remembered; reset them via the ⚙ button."
             "</ul>"

             "<h2>📝 Editing annotations (text bubbles)</h2>"
             "<ul>"
             "<li>Double-click below the spectrogram to add an annotation by typing."
             "<li>When editing an annotation, hit ENTER to stop editing."
             "<li>Click and drag an annotation to move it."
             "<li>When editing an annotation, hit shift+⬅/➡ to slightly move it horizontally."
             "<li>Right-click an existing annotation to delete it."
             "<li>Ctrl+Z / Ctrl+Shift+Z (or Ctrl+Y): undo / redo changes to the annotations (per audio file)."
             "<li>Ctrl+X: Remove all annotations of the current audio file; a blank slate!"
             "</ul>")

    def __init__(self, parent=None):
        super().__init__(parent, Qt.WindowType.Window)
        self.setWindowModality(Qt.WindowModality.NonModal)
        self.setWindowTitle("ToneSwiper help")
        font = QApplication.font()
        font.setPointSize(12)
        self.setFont(font)

        layout = QVBoxLayout(self)
        text = (self.text.replace('{scheme_help}', scheme.current.HELP_HTML)
                .replace('{gesture_help}', gestures.help_html(scheme.current.transcribe)))
        label = QLabel(text)
        label.setTextFormat(Qt.TextFormat.RichText)
        layout.addWidget(label)

    def display_panel(self):
        measurements.log('show_help')
        self.show()
        self.activateWindow()
        self.raise_()

    def toggle(self):
        if self.isVisible():
            self.close()
        else:
            self.display_panel()

    def keyPressEvent(self, event):
        if event.key() in (Qt.Key.Key_F1, Qt.Key.Key_Escape):
            self.close()
        else:
            super().keyPressEvent(event)

    def closeEvent(self, event):
        measurements.log('close_help')
        super().closeEvent(event)
