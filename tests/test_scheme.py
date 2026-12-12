import sys

import pytest

from toneswiper import scheme, todi, cli


@pytest.fixture(autouse=True)
def reset_scheme():
    yield
    scheme.reset()


def custom_scheme(tmp_path):
    """
    A modified copy of todi.py, as a user would make one.
    """
    source = open(todi.__file__).read().replace("'H': 'H*',", "'H': 'HIGH',")
    path = tmp_path / 'myscheme.py'
    path.write_text(source)
    return str(path)


def test_default_is_todi():
    assert scheme.current is todi


def test_load(tmp_path):
    scheme.load(custom_scheme(tmp_path))
    assert scheme.current.transcribe(['H']) == 'HIGH'
    assert scheme.current.transcribe(['L']) == 'L*'
    scheme.reset()
    assert scheme.current.transcribe(['H']) == 'H*'


def test_incomplete_scheme(tmp_path):
    path = tmp_path / 'bad.py'
    path.write_text('KEY_SYMBOLS = {}\n')
    with pytest.raises(ValueError, match='lacks: MODIFIER_SYMBOLS'):
        scheme.load(str(path))
    assert scheme.current is todi


def test_cli(tmp_path, make_audio, monkeypatch):
    audio = make_audio()
    monkeypatch.setattr(sys, 'argv', ['toneswiper', audio, '--scheme', custom_scheme(tmp_path)])
    cli.parse_args()
    assert scheme.current.transcribe(['H']) == 'HIGH'
    monkeypatch.setattr(sys, 'argv', ['toneswiper', audio, '--scheme', str(tmp_path / 'missing.py')])
    with pytest.raises(SystemExit):
        cli.parse_args()
