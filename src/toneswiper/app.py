"""
Entry point: parses arguments, sets up the Qt application and shows the main window.
"""
import sys
import logging
import signal

from PyQt6.QtCore import QTimer, qInstallMessageHandler
from PyQt6.QtWidgets import QApplication
from PyQt6.QtGui import QShortcut, QKeySequence

from . import ui_helpers, cli, events, desktop
from .help_window import HelpOverlay
from .window import ToneSwiperWindow

logger = logging.getLogger('toneswiper')


def main():
    """
    Starts the PyQt6 app and main window, and calls upon various ui_helpers for intercepting tab/shift+tab,
    mouse movements, mute some log messages, and sets up F1 for help window.
    """
    args = cli.parse_args()

    cli.setup_logging(verbose=args.verbose)
    events.setup(enabled=args.measure is not None, arguments=vars(args), log_dir=args.measure)

    if not (args.json or args.textgrid):
        logger.warning('Annotations will only be printed here on exit, not saved; use --json or --textgrid, '
                       'or choose a save target via the ⚙ button in the app.')

    app = QApplication(sys.argv)
    app.setStyle('fusion')
    app.setDesktopFileName(desktop.DESKTOP_FILE_NAME)  # lets Linux desktops find the icon
    if sys.platform.startswith('linux'):
        desktop.install_desktop_entry()
    icon = desktop.load_icon()

    qInstallMessageHandler(ui_helpers.custom_message_handler)

    window = ToneSwiperWindow(args.file, save_as_textgrids=args.textgrid, save_as_json=args.json)

    sys.excepthook = ui_helpers.exception_hook

    app.setWindowIcon(icon)
    window.setWindowIcon(icon)

    tab_interceptor = ui_helpers.TabInterceptor(lambda backward: (window.currently_pressed_keys_tracker.reset() or window.transcription_panel.tab_to_bubble(backward)))
    app.installEventFilter(tab_interceptor)

    help_box = HelpOverlay(window)
    QShortcut(QKeySequence("F1"), window, activated=help_box.display_panel)
    screen_geom = QApplication.primaryScreen().availableGeometry()
    help_box.move(screen_geom.right() - help_box.width(), screen_geom.top())

    # Ctrl+C in the terminal: close the window properly (which saves). The timer lets Python handle the
    # signal at all, since Qt's event loop otherwise blocks it.
    signal.signal(signal.SIGINT, lambda *_: window.close())
    signal_timer = QTimer()
    signal_timer.timeout.connect(lambda: None)
    signal_timer.start(200)

    window.resize(1200, 600)
    window.show()
    try:
        return app.exec()
    finally:
        signal.signal(signal.SIGINT, signal.SIG_DFL)  # the handler references the window; let it be cleaned up now


if __name__ == '__main__':
    raise SystemExit(main())
