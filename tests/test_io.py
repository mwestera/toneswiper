import json
import os
import sys

import pytest
import tgt

from toneswiper import io


def write_textgrid(path, tier, points, end_time):
    textgrid = tgt.core.TextGrid()
    textgrid.add_tier(tgt.core.PointTier(0, end_time, tier, [tgt.core.Point(t, text) for t, text in points]))
    tgt.write_to_file(textgrid, path, format='long')


def read_tier(path, tier):
    tier = tgt.io.read_textgrid(path).get_tier_by_name(tier)
    return [(p.time, p.text) for p in tier.points], tier.end_time


def test_textgrid_path_replaces_only_extension():
    assert io.textgrid_path_for('my.wav.files/a.wav') == 'my.wav.files/a.TextGrid'
    assert io.textgrid_path_for('a.mp3') == 'a.TextGrid'


def test_audio_duration_ms(make_audio):
    assert io.audio_duration_ms(make_audio(seconds=1.5)) == 1500


def test_textgrid_roundtrip_keeps_other_files_intact(make_audio):
    a, b = make_audio('a.wav', seconds=1, channels=2), make_audio('b.flac', seconds=2)
    write_textgrid(io.textgrid_path_for(b), 'ToDI', [(1.5, 'H*L')], end_time=2)

    loaded = io.load_from_textgrids([a, b], 'ToDI')
    assert loaded == {a: [], b: [(1500.0, 'H*L')]}

    durations = {path: io.audio_duration_ms(path) for path in (a, b)}
    io.write_to_textgrids([[(0.0, 'L%')], loaded[b]], [a, b], durations, 'ToDI')
    assert read_tier(io.textgrid_path_for(a), 'ToDI') == ([(0.0, 'L%')], 1.0)
    assert read_tier(io.textgrid_path_for(b), 'ToDI') == ([(1.5, 'H*L')], 2.0)
    assert not [f for f in os.listdir(os.path.dirname(a)) if f.endswith('.tmp')]


def test_write_textgrids_keeps_other_tiers(make_audio):
    a = make_audio()
    write_textgrid(io.textgrid_path_for(a), 'words', [(0.5, 'hallo')], end_time=1)
    io.write_to_textgrids([[(250, 'H*')]], [a], {a: 1000}, 'ToDI')
    assert read_tier(io.textgrid_path_for(a), 'words') == ([(0.5, 'hallo')], 1.0)
    assert io.textgrid_has_tier(io.textgrid_path_for(a), 'ToDI')


def test_json_roundtrip(tmp_path):
    path = str(tmp_path / 'out.json')
    data = {'a.wav': [[100.0, 'H*L']], 'b.wav': []}
    io.write_to_json(data, path)
    assert io.load_from_json(path) == data


def test_failed_write_leaves_original_file(tmp_path):
    path = tmp_path / 'out.json'
    path.write_text('{"keep": []}')
    with pytest.raises(TypeError):
        io.write_to_json({'x': object()}, str(path))
    assert json.loads(path.read_text()) == {'keep': []}
    assert os.listdir(tmp_path) == ['out.json']


def convert(monkeypatch, *args):
    monkeypatch.setattr(sys, 'argv', ['toneswiper-json2textgrid', *args])
    io.json_to_textgrids_main()


def test_json2textgrid(make_audio, tmp_path, monkeypatch):
    a = make_audio()
    json_path = tmp_path / 'annotations.json'
    json_path.write_text(json.dumps({'a.wav': [[500, 'H*L'], [900, 'L%']]}))
    monkeypatch.chdir(tmp_path.parent)  # json paths are resolved relative to the json file as a fallback

    convert(monkeypatch, str(json_path))
    assert read_tier(io.textgrid_path_for(a), 'ToDI') == ([(0.5, 'H*L'), (0.9, 'L%')], 1.0)

    with pytest.raises(SystemExit, match='already exists'):
        convert(monkeypatch, str(json_path))
    convert(monkeypatch, str(json_path), '--force')
    convert(monkeypatch, str(json_path), '--tier', 'other')
    assert io.textgrid_has_tier(io.textgrid_path_for(a), 'other')


def test_json2textgrid_missing_audio(tmp_path, monkeypatch):
    json_path = tmp_path / 'annotations.json'
    json_path.write_text(json.dumps({'nonexistent.wav': []}))
    with pytest.raises(SystemExit, match='not found'):
        convert(monkeypatch, str(json_path))


def test_load_errors(tmp_path):
    bad_json = tmp_path / 'bad.json'
    bad_json.write_text('{"a.wav": [[1, "H*"]')
    with pytest.raises(io.AnnotationFileError, match='not a valid JSON'):
        io.load_from_json(str(bad_json))
    other_json = tmp_path / 'other.json'
    other_json.write_text('[1, 2, 3]')
    with pytest.raises(io.AnnotationFileError, match='does not contain ToneSwiper annotations'):
        io.load_from_json(str(other_json))


def test_interval_tier_is_refused(make_audio):
    a = make_audio()
    textgrid = tgt.core.TextGrid()
    textgrid.add_tier(tgt.core.IntervalTier(0, 1, 'ToDI', [tgt.core.Interval(0, 1, 'x')]))
    tgt.write_to_file(textgrid, io.textgrid_path_for(a), format='long')
    with pytest.raises(io.AnnotationFileError, match='not a point tier'):
        io.load_from_textgrids([a], 'ToDI')


def test_match_json_entries(tmp_path, monkeypatch):
    (tmp_path / 'sub').mkdir()
    monkeypatch.chdir(tmp_path)
    data = {'sub/a.wav': [[1, 'H*']], str(tmp_path / 'b.wav'): [[2, 'L*']], 'elsewhere/c.wav': [[3, '%']],
            'd.wav': [[4, 'H%']]}
    transcriptions, unmatched = io.match_json_entries(
        data, ['sub/a.wav', 'b.wav', '../other/c.wav', 'x.wav'], str(tmp_path / 'annotations.json'))
    assert transcriptions == [[[1, 'H*']], [[2, 'L*']], [[3, '%']], []]  # same path, absolute path, same name, none
    assert unmatched == {'d.wav': [[4, 'H%']]}  # to be kept when saving
