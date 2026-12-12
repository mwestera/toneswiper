"""
Small pieces of Qt glue: tab handling, the scrollbar that controls playback, message and exception hooks.
"""
import sys
import logging
import traceback

from PyQt6.QtCore import Qt, QObject, QEvent
from PyQt6.QtWidgets import QApplication, QScrollBar, QStyleOptionSlider, QStyle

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
