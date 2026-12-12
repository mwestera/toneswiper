"""
The spectrogram with pitch track of an audio file: rendered into an image (render; free of Qt), and the images for the
panel (SpectrogramImages): rendered on demand, or ahead of time in a separate process (e.g., for the next and previous
files), so that switching files is quick. A separate process rather than a thread, so that rendering can't hold up the
audio (Python threads share one interpreter lock). Qt is only imported where needed, so the process doesn't load it.
"""
import collections
import concurrent.futures
import logging
import multiprocessing

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
import parselmouth
import soundfile

logger = logging.getLogger('toneswiper')


def render(path: str, width: int, height: int) -> np.ndarray:
    """
    The spectrogram with pitch track as an image of the given size: an array of shape (height, width, 4), RGBA.
    """
    fig = Figure(figsize=(width / 100, height / 100), dpi=100)
    canvas = FigureCanvasAgg(fig)
    ax = fig.add_subplot(111)
    pitch, spec, xmin, xmax = analyse(path)

    draw_spectrogram(spec, ax=ax)
    ax2 = ax.twinx()
    draw_pitch(pitch, ax=ax2)

    ax.set_xlim(xmin, xmax)

    rectangle = (0, 0, 1, 1)
    ax.set_position(rectangle)
    ax2.set_position(rectangle)

    canvas.draw()
    return np.asarray(canvas.buffer_rgba()).copy()


# Common settings for speech: a broadband spectrogram (short window), showing formants, vowel onsets, bursts, i.e.,
# the syllables (the pitch track shows the melody). Cf. Praat's defaults (except the time step: the image has about
# 5.6 ms per pixel at zoom 1, so finer steps would be lost).
WINDOW_LENGTH = .005  # s
TIME_STEP = .005  # s
FREQUENCY_STEP = 20  # Hz
MAXIMUM_FREQUENCY = 5000  # Hz
DYNAMIC_RANGE = 50  # dB, below the (nearly) loudest point
LOUDEST_PERCENTILE = 99.99  # rather than the very loudest point, which may be an outlier (making all else dark)


def analyse(path):
    """
    Pitch and spectrogram (parselmouth), and the sound's start and end time.
    """
    # Same decoder as the audio player, so that the spectrogram lines up exactly (e.g., mp3 decoders differ in padding).
    samples, sample_rate = soundfile.read(path, always_2d=True)
    snd = parselmouth.Sound(samples.T, sampling_frequency=sample_rate)
    pitch = snd.to_pitch(None)
    pre = snd.copy()
    pre.pre_emphasize()
    spec = pre.to_spectrogram(window_length=WINDOW_LENGTH, time_step=TIME_STEP, frequency_step=FREQUENCY_STEP,
                              maximum_frequency=MAXIMUM_FREQUENCY)
    return pitch, spec, snd.xmin, snd.xmax


def draw_spectrogram(spec, ax):
    """
    From parselmouth spectrogram to a matplotlib plot: gray, with an orange tint on top.
    """
    with np.errstate(divide='ignore'):
        db = (10 * np.log10(spec.values)).astype('float32')
    finite = db[np.isfinite(db)]
    vmax = np.percentile(finite, LOUDEST_PERCENTILE) if finite.size else 0
    vmin = vmax - DYNAMIC_RANGE
    db[~np.isfinite(db)] = vmin

    X, Y = spec.x_grid(), spec.y_grid()
    ax.imshow(db, origin='lower', aspect='auto', cmap='afmhot', alpha=.5, extent=[X[0], X[-1], Y[0], Y[-1]],
              vmin=vmin, vmax=vmax, zorder=1, interpolation='nearest')
    ax.axis(ymin=spec.ymin, ymax=spec.ymax)
    ax.imshow(db, origin='lower', aspect='auto', cmap='gray', extent=[spec.xmin, spec.xmax, 0, spec.ymax],
              vmin=vmin, vmax=vmax)


def draw_pitch(pitch, ax):
    """
    From parselmouth pitch track to a matplotlib plot: on a logarithmic scale (equal steps sound equally large),
    between robust bounds of this recording's pitch range (ignoring outliers such as octave errors).
    """
    pitch_values = pitch.selected_array['frequency']
    pitch_values[pitch_values == 0] = np.nan
    ax.plot(pitch.xs(), pitch_values, color=(0, 1, 1), linewidth=2)
    voiced = pitch_values[~np.isnan(pitch_values)]
    low, high = np.percentile(voiced, [5, 95]) if voiced.size else (75, 500)
    low, high = low / 1.25, high * 1.25  # (about 4 semitones of margin)
    if high / low < 2:  # at least an octave
        middle = np.sqrt(low * high)
        low, high = middle / np.sqrt(2), middle * np.sqrt(2)
    ax.set_yscale('log')
    ax.set_ylim(low, high)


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
            self.pending[key] = self.executor.submit(render, path, width, height)
        except Exception as e:  # e.g., processes not available: then it's just rendered when needed
            logger.debug(f'Cannot render ahead: {e}')

    def get_item(self, path: str, width: int, height: int):
        """
        A graphics item (QGraphicsPixmapItem) with the image: from the cache, from a background rendering (waiting for
        it if needed), or rendered now.
        """
        from PyQt6.QtWidgets import QGraphicsPixmapItem  # (here, so that the rendering process needn't load Qt)
        from PyQt6.QtGui import QImage, QPixmap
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
                array = render(path, width, height)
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
