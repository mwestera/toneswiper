import json
import logging

import pytest

from toneswiper import measurements


@pytest.fixture(autouse=True)
def reset_events_logger():
    yield
    logger = logging.getLogger('measurer')
    for handler in list(logger.handlers):
        handler.close()
        logger.removeHandler(handler)
    logger.setLevel(logging.CRITICAL + 1)


def read_log(log_dir):
    [path] = list(log_dir.iterdir())
    lines = path.read_text().splitlines()
    return [json.loads(line.split('] ', 1)[1]) for line in lines]


def test_disabled_writes_nothing(tmp_path):
    measurements.setup(enabled=False, arguments={}, log_dir=str(tmp_path / 'measurements'))
    measurements.log('seek', position=1)
    assert not (tmp_path / 'measurements').exists()


def test_enabled_writes_json_lines(tmp_path, caplog):
    log_dir = tmp_path / 'measurements'
    with caplog.at_level(logging.INFO, logger='toneswiper'):
        measurements.setup(enabled=True, arguments={'file': ['a.wav']}, log_dir=str(log_dir))
    [log_file] = list(log_dir.iterdir())
    assert str(log_file) in caplog.text  # tells the user where measurements go
    measurements.log('seek', method='forward', position=1500)
    measurements.log('save', transcriptions={'a.wav': [(1.0, 'H*')]})
    rows = read_log(log_dir)
    assert rows[0] == {'action': 'start', 'log_version': measurements.LOG_VERSION, 'arguments': {'file': ['a.wav']}}
    assert rows[1] == {'action': 'seek', 'method': 'forward', 'position': 1500}
    assert rows[2] == {'action': 'save', 'transcriptions': {'a.wav': [[1.0, 'H*']]}}
