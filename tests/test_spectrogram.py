import time

import numpy as np
import pytest

from toneswiper import spectrogram_render


def test_render(make_audio):
    image = spectrogram_render.render(make_audio(seconds=2, channels=2), width=360, height=200)
    assert image.shape == (200, 360, 4) and image.dtype == np.uint8
    assert image[..., :3].std() > 0  # not blank


try:
    from toneswiper import spectrogram
except ImportError:  # no Qt
    spectrogram = None


@pytest.mark.skipif(spectrogram is None, reason='needs PyQt6')
def test_prefetched_image_is_used(qapp, make_audio, monkeypatch):
    path = make_audio(seconds=2)
    images = spectrogram.SpectrogramImages()
    try:
        images.prefetch(path, 360, 200)
        images.pending[(path, 360, 200)].result(timeout=60)  # (rendered in a separate process)

        def no_rendering_here(*args):
            raise AssertionError('should have used the prefetched image')
        monkeypatch.setattr(spectrogram.spectrogram_render, 'render', no_rendering_here)
        images.get_item(path, 360, 200)
        images.get_item(path, 360, 200)  # now from the cache
        assert list(images.cache) == [(path, 360, 200)]
    finally:
        images.shutdown()


@pytest.mark.skipif(spectrogram is None, reason='needs PyQt6')
def test_cache_is_limited(qapp, make_audio):
    images = spectrogram.SpectrogramImages()
    images.MAX_CACHED = 2
    paths = [make_audio(f'{name}.wav', seconds=.5) for name in 'abc']
    for path in paths:
        images.get_item(path, 90, 50)
    assert [key[0] for key in images.cache] == paths[1:]


@pytest.mark.skipif(spectrogram is None, reason='needs PyQt6')
def test_shutdown_stops_rendering_ahead(qapp, make_audio):
    images = spectrogram.SpectrogramImages()
    images.prefetch(make_audio(seconds=30), 5400, 200)
    processes = list(images.executor._processes.values())
    images.shutdown()
    deadline = time.monotonic() + 10
    while any(process.is_alive() for process in processes) and time.monotonic() < deadline:
        time.sleep(.05)  # (rather than join(), which the executor's own thread may be doing at the same time)
    assert not any(process.is_alive() for process in processes)
    assert images.pending == {} and images.executor is None
