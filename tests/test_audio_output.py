import numpy as np
import pytest

from toneswiper.audio_output import PullAdapter


class Recorder:
    """
    Callback that fills each block with its block number, and records the DAC times it was given.
    """
    def __init__(self):
        self.dac_times = []

    def __call__(self, outdata, n_frames, time_info, status):
        outdata[:] = len(self.dac_times) / 10
        self.dac_times.append(time_info.outputBufferDacTime)


def test_reads_whole_frames_across_blocks():
    callback = Recorder()
    adapter = PullAdapter(callback, channels=2, blocksize=4, sample_rate=10)
    chunks = [adapter.read(n, frames_played=0, now=0.0) for n in (10, 30, 64)]  # bytes; frame = 8 bytes
    assert [len(chunk) for chunk in chunks] == [8, 24, 64]
    samples = np.frombuffer(b''.join(chunks), dtype='<f4').reshape(-1, 2)
    assert np.allclose(samples[:, 0], np.repeat([0, .1, .2], 4))
    assert len(callback.dac_times) == 3  # just enough blocks generated


def test_dac_time_from_frames_played():
    callback = Recorder()
    adapter = PullAdapter(callback, channels=1, blocksize=100, sample_rate=1000)
    adapter.read(800, frames_played=0, now=5.0)  # two blocks (4 bytes per frame)
    assert callback.dac_times == [5.0, 5.1]
    adapter.read(400, frames_played=150, now=6.0)  # 200 generated, 150 played: next block 50 frames from now
    assert callback.dac_times[2] == pytest.approx(6.05)
    adapter.reset()
    adapter.read(400, frames_played=0, now=7.0)
    assert callback.dac_times[3] == 7.0


def test_int16():
    adapter = PullAdapter(lambda out, *args: out.fill(2.0), channels=1, blocksize=4, sample_rate=10, int16=True)
    assert np.all(np.frombuffer(adapter.read(8, 0, 0.0), dtype='<i2') == 32767)  # clipped
