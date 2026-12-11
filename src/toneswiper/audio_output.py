"""
Audio output via Qt (QAudioSink), as a stream that calls back to fill each block of audio, on a separate thread,
with an estimate of when the block will be heard ('DAC time'). Stopping discards queued audio (i.e., is immediate).
"""
import functools
import logging
import time
import types

import numpy as np

logger = logging.getLogger('toneswiper')


class PullAdapter:
    """
    The Qt-independent part: turns requests for bytes into callback calls for whole blocks of frames, and estimates
    when each block will be heard, from how much of the output the device has played so far.
    """

    def __init__(self, callback, channels: int, blocksize: int, sample_rate: int, int16: bool = False):
        self.callback = callback
        self.channels = channels
        self.blocksize = blocksize
        self.sample_rate = sample_rate
        self.int16 = int16
        self.bytes_per_frame = channels * (2 if int16 else 4)
        self.reset()

    def reset(self):
        self.pending = b''  # generated but not yet handed over
        self.frames_generated = 0

    def read(self, max_bytes: int, frames_played: float, now: float) -> bytes:
        """
        Returns up to max_bytes of audio (whole frames). frames_played: how much the device has played so far;
        now: the current time, in the clock of the stream's .time.
        """
        max_bytes -= max_bytes % self.bytes_per_frame
        while len(self.pending) < max_bytes:
            outdata = np.zeros((self.blocksize, self.channels), dtype='float32')
            dac_time = now + max(0.0, self.frames_generated - frames_played) / self.sample_rate
            self.callback(outdata, self.blocksize, types.SimpleNamespace(outputBufferDacTime=dac_time), None)
            samples = (np.clip(outdata, -1, 1) * 32767).astype('<i2') if self.int16 else outdata.astype('<f4')
            self.pending += samples.tobytes()
            self.frames_generated += self.blocksize
        result, self.pending = self.pending[:max_bytes], self.pending[max_bytes:]
        return result


def open_output_stream(samplerate: int, channels: int, callback, blocksize: int):
    """
    Returns a started-up (but not yet playing) OutputStream; callback(outdata, n_frames, time_info, status) fills
    each block of outdata (numpy array of shape (n_frames, channels)), and time_info.outputBufferDacTime says when
    it will be heard (in the clock of the stream's .time).
    """
    return _output_stream_class()(samplerate, channels, callback, blocksize)


@functools.cache
def _output_stream_class():
    """
    Defines the Qt classes (importing QtMultimedia only when needed, so that PullAdapter can be used without it).
    """
    from PyQt6.QtCore import QObject, QThread, QIODevice, pyqtSignal, pyqtSlot, Qt
    from PyQt6.QtMultimedia import QAudioFormat, QAudioSink, QMediaDevices

    class _Device(QIODevice):
        def __init__(self, adapter, sink_ref):
            super().__init__()
            self.adapter = adapter
            self.sink_ref = sink_ref  # one-element list, filled once the sink exists

        def readData(self, max_bytes):
            sink = self.sink_ref[0]
            frames_played = sink.processedUSecs() / 1e6 * self.adapter.sample_rate if sink else 0
            return self.adapter.read(max_bytes, frames_played, time.monotonic())

        def writeData(self, data):
            return 0

        def isSequential(self):
            return True

        def bytesAvailable(self):
            return self.adapter.blocksize * self.adapter.bytes_per_frame + super().bytesAvailable()

    class _Worker(QObject):
        """
        Lives on the audio thread; owns the sink, so that audio is produced off the GUI thread.
        """
        def __init__(self, samplerate, channels, callback, blocksize):
            super().__init__()
            self.args = (samplerate, channels, callback, blocksize)
            self.sink = None

        @pyqtSlot()
        def setup(self):
            samplerate, channels, callback, blocksize = self.args
            audio_format = QAudioFormat()
            audio_format.setSampleRate(int(samplerate))
            audio_format.setChannelCount(channels)
            audio_format.setSampleFormat(QAudioFormat.SampleFormat.Float)
            device = QMediaDevices.defaultAudioOutput()
            int16 = not device.isFormatSupported(audio_format)
            if int16:
                audio_format.setSampleFormat(QAudioFormat.SampleFormat.Int16)
            self.adapter = PullAdapter(callback, channels, blocksize, int(samplerate), int16=int16)
            self.sink = QAudioSink(device, audio_format)
            self.sink.setBufferSize(2 * blocksize * self.adapter.bytes_per_frame)
            self.sink_ref = [self.sink]
            self.device = _Device(self.adapter, self.sink_ref)
            self.device.open(QIODevice.OpenModeFlag.ReadOnly)
            logger.debug(f'Qt audio output: {device.description()}, {audio_format.sampleFormat().name}')

        @pyqtSlot()
        def start(self):
            self.adapter.reset()
            self.sink.start(self.device)

        @pyqtSlot()
        def stop(self):
            self.sink.reset()  # drop queued audio, which stop() may otherwise still play (overlapping a restart)
            self.sink.stop()

        @pyqtSlot()
        def close(self):
            self.stop()
            self.device.close()

    class OutputStream(QObject):
        _setup = pyqtSignal()
        _start = pyqtSignal()
        _stop = pyqtSignal()
        _close = pyqtSignal()

        def __init__(self, samplerate, channels, callback, blocksize, **kwargs):
            super().__init__()
            self.thread = QThread()
            self.worker = _Worker(samplerate, channels, callback, blocksize)
            self.worker.moveToThread(self.thread)
            blocking = Qt.ConnectionType.BlockingQueuedConnection  # i.e., return only once done
            for signal, slot in [(self._setup, self.worker.setup), (self._start, self.worker.start),
                                 (self._stop, self.worker.stop), (self._close, self.worker.close)]:
                signal.connect(slot, blocking)
            self.thread.start()
            self._setup.emit()
            self.closed = False

        @property
        def time(self) -> float:
            return time.monotonic()

        def start(self):
            self._start.emit()

        def stop(self):
            self._stop.emit()

        def close(self):
            if self.closed:
                return
            self.closed = True
            self._close.emit()
            self.thread.quit()
            self.thread.wait()

    return OutputStream
