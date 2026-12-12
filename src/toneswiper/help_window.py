"""
The help window (F1).
"""
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QApplication, QWidget, QVBoxLayout, QLabel

from . import scheme, events, gestures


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
        events.log('show_help')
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
        events.log('close_help')
        super().closeEvent(event)
