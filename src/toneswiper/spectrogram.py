"""
Spectrogram images for the panel, rendered by spectrogram_render.py: on demand, or ahead of time in a separate process
(e.g., for the next and previous files), so that switching files is quick. A separate process rather than a thread,
so that rendering can't hold up the audio (Python threads share one interpreter lock).
"""
import collections
import concurrent.futures
import logging
import multiprocessing

from PyQt6.QtWidgets import QGraphicsPixmapItem
from PyQt6.QtGui import QImage, QPixmap

from . import spectrogram_render

logger = logging.getLogger('toneswiper')


class SpectrogramImages:

    MAX_CACHED = 6  # images, for files recently shown or rendered ahead (each up to tens of MBs)

    def __init__(self):
        self.cache = collections.OrderedDict()  # (path, width, height) -> QPixmap, least recently used first
        self.pending = {}  # (path, width, height) -> Future of an RGBA array
        self.executor = None  # started upon the first prefetch

    def prefetch(self, path: str, width: int, height: int) -> None:
        """
        Starts rendering this image in the background, unless it's already there (or on its way).
        """
        key = (path, width, height)
        if key in self.cache or key in self.pending:
            return
        try:
            if self.executor is None:
                # 'spawn': a fresh process, rather than a fork of this one with its Qt and audio threads
                self.executor = concurrent.futures.ProcessPoolExecutor(
                    max_workers=1, mp_context=multiprocessing.get_context('spawn'))
            self.pending[key] = self.executor.submit(spectrogram_render.render, path, width, height)
        except Exception as e:  # e.g., processes not available: then it's just rendered when needed
            logger.debug(f'Cannot render ahead: {e}')

    def get_item(self, path: str, width: int, height: int) -> QGraphicsPixmapItem:
        """
        A graphics item with the image: from the cache, from a background rendering (waiting for it if needed),
        or rendered now.
        """
        key = (path, width, height)
        if key not in self.cache:
            array = None
            future = self.pending.pop(key, None)
            if future is not None and not future.cancel():  # (cancelled if still queued: quicker to render now)
                try:
                    array = future.result()
                except Exception as e:
                    logger.debug(f'Rendering ahead failed ({e}); rendering now.')
            if array is None:
                array = spectrogram_render.render(path, width, height)
            height_px, width_px = array.shape[:2]
            image = QImage(array.data, width_px, height_px, 4 * width_px, QImage.Format.Format_RGBA8888)
            self.cache[key] = QPixmap.fromImage(image)  # (a copy, so array can go)
        self.cache.move_to_end(key)
        while len(self.cache) > self.MAX_CACHED:
            self.cache.popitem(last=False)
        return QGraphicsPixmapItem(self.cache[key])

    def shutdown(self):
        """
        Stops rendering ahead (to be called when closing).
        """
        if self.executor is not None:
            processes = list(getattr(self.executor, '_processes', {}).values())  # (private, hence the care)
            self.executor.shutdown(wait=False, cancel_futures=True)
            for process in processes:  # don't wait for a rendering in progress (Python would, at exit)
                try:
                    process.terminate()
                except Exception:  # e.g., already ended
                    pass
            self.executor = None
        self.pending.clear()
