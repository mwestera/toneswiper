"""
Audio playback with time stretching (slower playback at the same pitch) and a delayed 'ghost' position.
"""
import logging
import threading

from PyQt6.QtCore import Qt, QTimer, QObject

import numpy
import soundfile
import pylibrb

from .audio_output import open_output_stream

logger = logging.getLogger('toneswiper')

class AudioPlayer(QObject):
    """
    Streams audio through a time stretcher (slower playback at the same pitch), and estimates the current position
    between callbacks for a smoothly moving progress bar (self.estimate_current_position), as well as a delayed
    'ghost' position for timing annotations (self.actual_ghost_delay).
    """

    # UI things
    SEEK_STEP_FRAMES = 24000
    SEEK_STEP_DELTA = 1000

    GHOST_DELAY_FRAMES = 8000
    GHOST_DELAY_DELTA_FRAMES = 2000
    GHOST_COUNTDOWN_PERIOD = 3

    PLAYBACK_RATE = 1
    PLAYBACK_RATE_DELTA = .1
    CHUNK_SIZE = 4096  # smaller gives more clicks; bigger is slower and less reactive

    SCRUB_GAIN = .6  # volume while scrolling/seeking repeatedly (otherwise fragments sound like a chorus)
    SCRUB_RELEASE_MS = 150  # back to full volume after this long without scrolling

    MAX_PLAYBACK_RATE = 1.0
    MIN_PLAYBACK_RATE = 0.4

    def __init__(self):
        """
        Instantiates the audio player, connects it to the audio output, and sets up
        bookkeeping attributes for estimation of current position.

        If getposition_interval_ms is specified, will sync the queue with calls to estimate_current_position.
        """
        super().__init__()

        # Bookkeeping to extrapolate current position for a smoother moving progress bar:
        self.last_pos_played = 0
        self.time_of_last_pos = None  # for latency
        self.current_pos_consumed = 0
        self.current_pos_played = 0
        self.will_end_in_frames = None

        self.audiostream = None
        self.stretcher = None
        self.sample_rate = None
        self.n_channels = 1
        self.audio_data = None
        self.is_playing = False
        self.duration_ms = None
        self.n_frames = None
        self.sample_rate_ms = None

        # The audio callback runs on the audio thread; guards position/stretcher state shared with the GUI thread.
        self._lock = threading.Lock()

        # Also store a 'ghost' of the playback position, with some delay
        self.actual_ghost_delay = self.GHOST_DELAY_FRAMES
        self.decreasing_ghost_delay = False
        self.ghost_countdown = QTimer(self)
        self.ghost_countdown.setTimerType(Qt.TimerType.PreciseTimer)
        self.ghost_countdown.setInterval(self.GHOST_COUNTDOWN_PERIOD)
        self.ghost_countdown.timeout.connect(self.manage_ghost_delay)
        self.ghost_countdown.start()

        # Volume, lowered while scrolling; changes are faded in over one block (in the audio callback):
        self.gain = 1.0
        self.applied_gain = 1.0
        self.scrub_timer = QTimer(self)
        self.scrub_timer.setSingleShot(True)
        self.scrub_timer.setInterval(self.SCRUB_RELEASE_MS)
        self.scrub_timer.timeout.connect(self.end_scrub)

    def load_file(self, path: str) -> None:
        """
        Loads an audio file, setting up the rubberband stretcher and audiostream
        """
        self.is_playing = False
        if self.audiostream:
            self.audiostream.stop()
            self.audiostream.close()

        self.audio_data, self.sample_rate = soundfile.read(path, dtype='float32', always_2d=True)  # (frames, channels)
        self.n_frames = len(self.audio_data)
        self.sample_rate_ms = self.sample_rate / 1000
        self.duration_ms = int((self.n_frames / self.sample_rate_ms))
        self.n_channels = self.audio_data.shape[1]

        self.stretcher = pylibrb.RubberBandStretcher(
            sample_rate=self.sample_rate,
            channels=self.n_channels,
            options=pylibrb.Option.PROCESS_REALTIME | pylibrb.Option.ENGINE_FINER,
        )
        self.stretcher.time_ratio = 1 / self.PLAYBACK_RATE
        self.stretcher.set_max_process_size(self.CHUNK_SIZE)

        self.will_end_in_frames = None
        self.decreasing_ghost_delay = False
        self.actual_ghost_delay = self.GHOST_DELAY_FRAMES

        self.audiostream = open_output_stream(
            samplerate=self.sample_rate,
            channels=self.n_channels,
            callback=self.audio_callback,
            blocksize=self.CHUNK_SIZE,
        )

        self.set_position(0)

        logger.debug(f'Audio loaded: {self.n_frames=} ({self.sample_rate=}; {self.n_channels})')

    def audio_callback(self, outdata, n_frames, time, status):
        """
        As called by the output stream (see open_output_stream), on its own thread.
        """
        with self._lock:
            if self.current_pos_played >= len(self.audio_data):
                outdata.fill(0)
                return
            self.stretcher.time_ratio = 1/self.PLAYBACK_RATE

            # Feed the stretcher only as much input as it needs to produce n_frames of output; feeding a fixed
            # amount per callback makes its output buffer grow without bound when slowed down.
            n_input_frames = 0
            while self.stretcher.available() < n_frames:
                n_required = min(max(self.stretcher.get_samples_required(), 1), self.CHUNK_SIZE)
                start = self.current_pos_consumed + n_input_frames
                chunk = self.audio_data[start:start + n_required]
                if len(chunk) < n_required:  # past the end: pad with silence to flush the stretcher
                    chunk = numpy.concatenate([chunk, numpy.zeros((n_required - len(chunk), self.n_channels), dtype=chunk.dtype)])
                self.stretcher.process(numpy.ascontiguousarray(chunk.T))
                n_input_frames += n_required
            n_input_frames = min(n_input_frames, self.n_frames - self.current_pos_consumed)

            audio_stretched = self.stretcher.retrieve(n_frames).transpose()

            n_output_frames = min(len(audio_stretched), len(outdata))
            gain = numpy.linspace(self.applied_gain, self.gain, n_output_frames, dtype='float32')[:, None]
            outdata[:n_output_frames, :] = audio_stretched[:n_output_frames, :] * gain
            self.applied_gain = self.gain
            if n_output_frames < len(outdata):
                outdata[n_output_frames:, :] = 0

            self.last_pos_played = self.current_pos_played
            self.time_of_last_pos = time.outputBufferDacTime * 1000
            self.current_pos_consumed += n_input_frames
            self.current_pos_played += n_output_frames * (self.PLAYBACK_RATE if self.PLAYBACK_RATE < 1.0 else 1.0)  # n_output_frames only goes BELOW, never ABOVE chunk size

            latency_ms = (time.outputBufferDacTime * 1000 - self.audiostream.time * 1000)

            logger.debug(f'Playback: {self.current_pos_consumed=:.0f}, {self.current_pos_played=:.0f} ({latency_ms=}; total {self.n_frames=})')

            # project when the end of audio will be (for ghost line position):
            if self.current_pos_played >= self.n_frames and not self.last_pos_played >= self.n_frames:
                self.will_end_in_frames = int(self.n_frames - self.last_pos_played + self.ms_to_frame(latency_ms))
                logger.debug(f'Projecting audio end: {self.will_end_in_frames=}')

    def set_position(self, frame):
        """
        Called to change the current position in the audio signal (frame), doing bookkeeping mostly to make sure
        that position estimation and audio stretching keep working.
        """
        logger.debug(f'setPosition {frame}')
        with self._lock:
            self.current_pos_consumed = self.current_pos_played = int(min(max(0, frame), self.n_frames))
            if self.stretcher is not None:
                self.stretcher.reset()
            self.last_pos_played = self.current_pos_consumed
            self.time_of_last_pos = self.stream_time_ms()

    def stream_time_ms(self) -> float | None:
        """
        Current time of the audio stream, or None if the stream is closed or unavailable.
        """
        return self.audiostream.time * 1000 if self.audiostream else None

    def estimate_current_position(self) -> int:
        """
        Estimates current position from last position and time_of_last_position.
        (Because at least some audio back-ends update position only once every 50-100ms.)
        """
        if self.is_playing and self.time_of_last_pos is not None and (now := self.stream_time_ms()) is not None:
            delta = now - self.time_of_last_pos
        else:
            delta = 0
        estimated_position = self.last_pos_played + self.ms_to_frame(delta)
        estimated_position = int(max(min(estimated_position, self.n_frames), 0))
        return estimated_position

    def ms_to_frame(self, ms):
        """
        Convert a duration in ms of audio to the corresponding number of audio frames, taking
        playback rate into account.
        """
        return int(ms * self.sample_rate_ms) * self.PLAYBACK_RATE

    def frame_to_original_ms(self, frame):
        """
        Converts a specific audio frame to the original audio ms position, disregarding playback rate.
        This enables mapping current position back to absolute time stamps for the annotations.
        """
        return int(frame / self.sample_rate_ms)

    def frame_to_ms(self, frame):
        """
        Converts number of frames to number of milliseconds, taking playback rate into account.
        """
        return int(frame / self.sample_rate_ms) / self.PLAYBACK_RATE

    def scrub(self):
        """
        To be called upon each scroll/seek step: lowers the volume until scrolling stops for a moment.
        """
        self.gain = self.SCRUB_GAIN
        self.scrub_timer.start()

    def end_scrub(self):
        self.gain = 1.0

    def manage_ghost_delay(self):
        """
        The 'ghost' position always has the same delay behind the playback position, unless the playback position reaches
        the end of the audio; then it starts to slowly catch up, with rate depending on the playback rate.
        This function is repeatedly called on a tight timer.
        """
        if self.is_playing:
            if self.will_end_in_frames is not None:
                if self.will_end_in_frames > 0:
                    self.will_end_in_frames -= self.GHOST_COUNTDOWN_PERIOD * self.PLAYBACK_RATE * self.sample_rate_ms
                if self.will_end_in_frames <= 0:
                    self.set_position(self.n_frames)
                    self.actual_ghost_delay = self.GHOST_DELAY_FRAMES
                    self.decreasing_ghost_delay = True
                    self.will_end_in_frames = None
                    logger.debug(f'Starting ghost catchup: {self.actual_ghost_delay=}')
            if self.decreasing_ghost_delay:
                self.actual_ghost_delay = int(self.actual_ghost_delay - self.ms_to_frame(self.GHOST_COUNTDOWN_PERIOD))
                if self.actual_ghost_delay <= 0:
                    logger.debug('Ghost caught up!')
                    self.decreasing_ghost_delay = False
                    self.pause()

    def close(self):
        """
        Stops timers and releases the audio stream; the player is unusable afterwards.
        """
        self.ghost_countdown.stop()
        self.scrub_timer.stop()
        if self.audiostream:
            self.pause()
            self.audiostream.close()
            self.audiostream = None
        self.stretcher = None  # release now: alive at interpreter exit, pylibrb (nanobind) warns about 'leaks'

    def pause(self):
        if self.audiostream:
            pos = self.estimate_current_position()
            self.audiostream.stop()
            self.set_position(pos)
            self.is_playing = False

    def position_ms(self) -> int:
        """
        Current (estimated) position in ms of the original audio.
        """
        return self.frame_to_original_ms(self.estimate_current_position())

    def ghost_delay_ms(self) -> int:
        return self.frame_to_original_ms(self.GHOST_DELAY_FRAMES)

    def seek_step_ms(self) -> int:
        return self.frame_to_original_ms(self.SEEK_STEP_FRAMES)

    # Remainder of this class are functions for handling the various hotkeys:
    def decrease_ghost_delay(self):
        self.GHOST_DELAY_FRAMES = max(0, self.GHOST_DELAY_FRAMES - self.GHOST_DELAY_DELTA_FRAMES)
        if not self.decreasing_ghost_delay:
            self.actual_ghost_delay = self.GHOST_DELAY_FRAMES

    def increase_ghost_delay(self):
        self.GHOST_DELAY_FRAMES = min(self.GHOST_DELAY_FRAMES + self.GHOST_DELAY_DELTA_FRAMES, self.n_frames)
        if not self.decreasing_ghost_delay:
            self.actual_ghost_delay = self.GHOST_DELAY_FRAMES

    def toggle_play_pause(self) -> None:
        if self.is_playing:
            self.pause()
        else:
            self.time_of_last_pos = None
            if self.current_pos_consumed == self.n_frames:
                if self.actual_ghost_delay <= 0:
                    self.set_position(0)
                    self.actual_ghost_delay = self.GHOST_DELAY_FRAMES
                    self.decreasing_ghost_delay = False
            self.is_playing = True
            self.audiostream.start()

    def increase_seek_step(self):
        self.SEEK_STEP_FRAMES = min(16000 * 10, self.SEEK_STEP_FRAMES + self.SEEK_STEP_DELTA)

    def decrease_seek_step(self):
        self.SEEK_STEP_FRAMES = max(4000, self.SEEK_STEP_FRAMES - self.SEEK_STEP_DELTA)

    def seek_forward(self):
        self.seek_position_relative(self.SEEK_STEP_FRAMES)

    def seek_backward(self):
        self.seek_position_relative(-self.SEEK_STEP_FRAMES)

    def seek_home(self):
        self.will_end_in_frames = None
        self.actual_ghost_delay = self.GHOST_DELAY_FRAMES
        self.decreasing_ghost_delay = False
        self.set_position(0)

    def seek_end(self):
        self.will_end_in_frames = None
        self.actual_ghost_delay = 0
        self.decreasing_ghost_delay = False
        self.set_position(self.n_frames)
        self.pause()

    def seek_position_relative(self, delta_frames: int) -> None:
        self.seek_position_absolute(self.estimate_current_position() + delta_frames)

    def seek_position_absolute(self, frame: int) -> None:
        is_playing = self.is_playing
        self.pause()
        self.will_end_in_frames = None
        self.decreasing_ghost_delay = False
        self.actual_ghost_delay = self.GHOST_DELAY_FRAMES
        self.set_position(frame)
        if is_playing:
            self.toggle_play_pause()

    def increase_playback_rate(self) -> bool:
        """
        Returns whether the rate changed (i.e., wasn't at its limit already).
        """
        return self.change_playback_rate(+self.PLAYBACK_RATE_DELTA)

    def decrease_playback_rate(self) -> bool:
        """
        Returns whether the rate changed (i.e., wasn't at its limit already).
        """
        return self.change_playback_rate(-self.PLAYBACK_RATE_DELTA)

    def change_playback_rate(self, delta: float) -> bool:
        """
        Changes the rate without interrupting playback: the stretcher adapts on the fly (in the audio callback).
        (Stopping and restarting the stream instead made old and new audio overlap with Qt's audio output.)
        """
        new_rate = round(min(max(self.PLAYBACK_RATE + delta, self.MIN_PLAYBACK_RATE), self.MAX_PLAYBACK_RATE), 1)
        if new_rate == self.PLAYBACK_RATE:
            return False
        with self._lock:
            self.PLAYBACK_RATE = new_rate
        return True

    SETTINGS = ('PLAYBACK_RATE', 'GHOST_DELAY_FRAMES', 'SEEK_STEP_FRAMES')  # user-adjustable, remembered

    def get_settings(self) -> dict:
        return {name: getattr(self, name) for name in self.SETTINGS}

    def apply_settings(self, settings: dict) -> None:
        """
        Sets user-adjustable settings (see SETTINGS); names missing from `settings` revert to their defaults.
        """
        was_playing = self.is_playing
        if self.audiostream:
            self.pause()
        for name in self.SETTINGS:
            if name in settings:
                setattr(self, name, settings[name])
            elif name in self.__dict__:
                delattr(self, name)  # falls back to the class default
        self.PLAYBACK_RATE = round(min(max(self.PLAYBACK_RATE, self.MIN_PLAYBACK_RATE), self.MAX_PLAYBACK_RATE), 1)
        self.GHOST_DELAY_FRAMES, self.SEEK_STEP_FRAMES = int(self.GHOST_DELAY_FRAMES), int(self.SEEK_STEP_FRAMES)
        if not self.decreasing_ghost_delay:
            self.actual_ghost_delay = self.GHOST_DELAY_FRAMES
        if self.audiostream:
            self.stretcher.reset()
            if was_playing:
                self.toggle_play_pause()
