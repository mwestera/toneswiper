import os

import numpy as np
import pytest
import soundfile

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')  # GUI tests without showing windows


@pytest.fixture
def make_audio(tmp_path):
    """
    Writes a short noise file (seconds, channels, extension) to tmp_path and returns its path as a string.
    """
    def make(name='a.wav', seconds=1.0, channels=1, sample_rate=16000):
        path = tmp_path / name
        samples = np.random.default_rng(0).uniform(-.5, .5, (int(seconds * sample_rate), channels))
        soundfile.write(path, samples, sample_rate)
        return str(path)
    return make


class FakeStream:
    """
    Stands in for audioplayer's OutputStream (no audio device needed); tests call the audio callback themselves.
    """
    def __init__(self, **kwargs):
        self.closed = False

    @property
    def time(self):
        return 1.0

    def start(self):
        pass

    def stop(self):
        pass

    def close(self):
        self.closed = True


@pytest.fixture
def fake_audio_stream(monkeypatch):
    from toneswiper import audioplayer
    monkeypatch.setattr(audioplayer, 'open_output_stream', FakeStream)
