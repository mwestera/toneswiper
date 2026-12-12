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
    spec = pre.to_spectrogram(window_length=0.05, time_step=0.02, frequency_step=25, maximum_frequency=4000)
    return pitch, spec, snd.xmin, snd.xmax


def draw_spectrogram(spec, ax, dynamic_range=70):
    """
    From parselmouth spectrogram to a matplotlib plot.
    """
    data = 10 * np.log10(np.maximum(spec.values, 1e-10))
    vmax = data.max()
    vmin = vmax - dynamic_range

    # Orange tint on top of the gray spectrogram (drawn as an image rather than a pcolormesh: looks the same, faster)
    X, Y = spec.x_grid(), spec.y_grid()
    with np.errstate(divide='ignore'):
        sg_db = 10 * np.log10(spec.values)
    ax.imshow(sg_db, origin='lower', aspect='auto', cmap='afmhot', alpha=.5, extent=[X[0], X[-1], Y[0], Y[-1]],
              vmin=sg_db.max() - dynamic_range, zorder=1, interpolation='nearest')
    ax.axis(ymin=spec.ymin, ymax=spec.ymax)

    ax.imshow(data, origin='lower', aspect='auto', cmap='gray', extent=[spec.xmin, spec.xmax, 0, spec.ymax], vmin=vmin,
              vmax=vmax)
    ax.set_ylabel('Frequency (Hz)')


def draw_pitch(pitch, ax):
    """
    From parselmouth pitch track to a matplotlib plot.
    """
    pitch_values = pitch.selected_array['frequency']
    pitch_values[pitch_values == 0] = np.nan
    times = pitch.xs()
    ax.plot(times, pitch_values, color=(0, 1, 1), linewidth=2)
    # ax.set_ylim(0, 1000)
    ax.set_ylabel('Pitch (Hz)')

