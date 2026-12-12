"""
Rendering the spectrogram with pitch track of an audio file into an image (an RGBA numpy array).
Free of Qt, so that it can run in a separate process (see spectrogram.SpectrogramImages).
"""
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

import parselmouth
import soundfile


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
