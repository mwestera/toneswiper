import numpy as np
import pytest

try:
    from toneswiper import audio
except ImportError:  # no Qt
    pytest.skip('needs PyQt6', allow_module_level=True)


class FakeTime:
    outputBufferDacTime = 1.0


@pytest.fixture
def player(qapp, fake_audio_stream, make_audio):
    players = []

    def make(**audio_kwargs):
        p = audio.AudioPlayer()
        p.load_file(make_audio(**audio_kwargs))
        players.append(p)
        return p
    yield make
    for p in players:
        p.close()


@pytest.mark.parametrize('channels', [1, 2])
@pytest.mark.parametrize('rate', [0.4, 0.7, 1.0])
def test_plays_through_at_rate(player, channels, rate):
    p = player(seconds=3, channels=channels)
    p.PLAYBACK_RATE = rate
    out = np.zeros((p.CHUNK_SIZE, channels), dtype='float32')
    blocks = 0
    while p.current_pos_played < p.n_frames and blocks < 1000:
        p.audio_callback(out, p.CHUNK_SIZE, FakeTime, None)
        blocks += 1
    assert blocks == pytest.approx(p.n_frames / rate / p.CHUNK_SIZE, abs=2)
    assert p.current_pos_consumed == p.n_frames
    assert p.stretcher.available() < p.CHUNK_SIZE  # no growing backlog


def test_settings(player):
    p = player()
    p.apply_settings({'PLAYBACK_RATE': 0.7000001, 'GHOST_DELAY_FRAMES': 6000.0, 'SEEK_STEP_FRAMES': 20000.0})
    assert p.get_settings() == {'PLAYBACK_RATE': 0.7, 'GHOST_DELAY_FRAMES': 6000, 'SEEK_STEP_FRAMES': 20000}
    assert p.actual_ghost_delay == 6000
    p.apply_settings({'PLAYBACK_RATE': 3.0})
    assert p.PLAYBACK_RATE == p.MAX_PLAYBACK_RATE
    p.apply_settings({})
    assert p.get_settings() == {name: getattr(audio.AudioPlayer, name) for name in audio.AudioPlayer.SETTINGS}


def test_playback_rate_limits(player):
    p = player()
    assert not p.increase_playback_rate()  # already at maximum
    assert p.decrease_playback_rate()
    assert p.PLAYBACK_RATE == pytest.approx(0.9)


def test_seek_after_close(player):  # e.g., Qt scrolling the view while the window is destroyed
    p = player(seconds=1)
    p.toggle_play_pause()
    p.close()
    assert p.audiostream is None
    p.seek_position_absolute(8000)
    assert p.position_ms() == 500


def test_rate_change_while_playing(player):
    p = player(seconds=4)
    p.toggle_play_pause()
    out = np.zeros((p.CHUNK_SIZE, 1), dtype='float32')
    positions = []
    for block in range(60):
        if block == 5:
            assert p.decrease_playback_rate() and p.decrease_playback_rate()
            assert p.is_playing  # not interrupted
        p.audio_callback(out, p.CHUNK_SIZE, FakeTime, None)
        positions.append(p.current_pos_played)
        if p.current_pos_played >= p.n_frames:
            break
    assert positions == sorted(positions)
    # 5 blocks at full speed, the rest at 0.8:
    assert len(positions) == pytest.approx(5 + (p.n_frames - 5 * p.CHUNK_SIZE) / 0.8 / p.CHUNK_SIZE, abs=2)
    assert p.stretcher.available() < p.CHUNK_SIZE


def test_scrub_lowers_volume_with_fades(player):
    scrubbing, reference = player(seconds=3), player(seconds=3)  # identical, except for scrubbing
    for p in (scrubbing, reference):
        p.toggle_play_pause()
    n = scrubbing.CHUNK_SIZE
    out, out_reference = np.zeros((n, 1), dtype='float32'), np.zeros((n, 1), dtype='float32')
    gains = []
    for block in range(10):
        if block == 4:
            scrubbing.scrub()
        if block == 7:
            scrubbing.end_scrub()  # normally by timer
        scrubbing.audio_callback(out, n, FakeTime, None)
        reference.audio_callback(out_reference, n, FakeTime, None)
        audible = np.abs(out_reference[:, 0]) > 1e-3
        gains.append(np.interp(np.arange(n), np.flatnonzero(audible), out[audible, 0] / out_reference[audible, 0]))

    low, fade = scrubbing.SCRUB_GAIN, np.linspace(0, 1, n)
    assert np.allclose(gains[3], 1, atol=1e-3)
    assert np.allclose(gains[4], 1 - fade * (1 - low), atol=1e-3)  # fading down
    assert np.allclose(gains[5], low, atol=1e-3)
    assert np.allclose(gains[7], low + fade * (1 - low), atol=1e-3)  # fading back up
    assert np.allclose(gains[8], 1, atol=1e-3)
