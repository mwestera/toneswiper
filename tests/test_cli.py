import os
import sys

import pytest

from toneswiper import cli


def parse(monkeypatch, *args):
    monkeypatch.setattr(sys, 'argv', ['toneswiper', *args])
    return cli.parse_args()


def test_accepts_audio_formats(make_audio, monkeypatch):
    files = [make_audio('a.wav'), make_audio('b.flac'), make_audio('c.ogg')]
    args = parse(monkeypatch, *files, '--textgrid')
    assert args.file == files and args.textgrid == 'ToDI'


def test_rejects_non_audio(tmp_path, monkeypatch):
    path = tmp_path / 'notes.txt'
    path.write_text('hello')
    with pytest.raises(SystemExit):
        parse(monkeypatch, str(path))


def test_rejects_missing_file(tmp_path, monkeypatch):
    with pytest.raises(SystemExit):
        parse(monkeypatch, str(tmp_path / 'missing.wav'))


def test_textgrid_needs_distinct_names(make_audio, monkeypatch):
    files = [make_audio('a.wav'), make_audio('a.flac')]
    assert parse(monkeypatch, *files).file == files  # fine without --textgrid
    with pytest.raises(SystemExit):
        parse(monkeypatch, *files, '--textgrid')


def test_json_and_textgrid_are_exclusive(make_audio, monkeypatch):
    with pytest.raises(SystemExit):
        parse(monkeypatch, make_audio(), '--textgrid', '--json', 'x.json')


@pytest.mark.parametrize('args, measure, textgrid', [
    ([], None, None),
    (['--measure'], 'measurements', None),
    (['--measure', 'logs/anna'], 'logs/anna', None),
    (['-m', 'logs', '-t', 'tier2'], 'logs', 'tier2'),
])
def test_optional_values(make_audio, monkeypatch, args, measure, textgrid):
    parsed = parse(monkeypatch, make_audio(), *args)
    assert (parsed.measure, parsed.textgrid) == (measure, textgrid)


def test_file_after_option_is_not_its_value(make_audio, monkeypatch):
    a, b = make_audio('a.wav'), make_audio('b.wav')
    parsed = parse(monkeypatch, '--textgrid', a, '--measure', b)
    assert parsed.file == [a, b] and parsed.textgrid == 'ToDI' and parsed.measure == 'measurements'
    parsed = parse(monkeypatch, '-m', a)  # a single file, which argparse alone would have taken as the folder
    assert parsed.file == [a] and parsed.measure == 'measurements'


def test_unwritable_json(make_audio, tmp_path, monkeypatch):
    with pytest.raises(SystemExit):
        parse(monkeypatch, make_audio(), '--json', str(tmp_path / 'missing_folder' / 'out.json'))
    if os.geteuid() != 0:  # (root can write anywhere)
        read_only = tmp_path / 'read_only'
        read_only.mkdir()
        read_only.chmod(0o500)
        try:
            with pytest.raises(SystemExit):
                parse(monkeypatch, make_audio(), '--json', str(read_only / 'out.json'))
        finally:
            read_only.chmod(0o700)
    parse(monkeypatch, make_audio(), '--json', str(tmp_path / 'out.json'))  # fine
