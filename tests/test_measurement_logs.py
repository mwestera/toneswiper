import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'scripts'))
import measurement_logs  # noqa: E402


def rows(*events):
    return [{'time': i, 'action': action, **fields} for i, (action, fields) in enumerate(events)]


def test_translates_to_version_1():
    v2 = rows(
        ('start', dict(log_version=2, arguments={'textgrid': 'a-b'})),
        ('load_sound', dict(method='start', path='a.wav', duration=10000, framerate=16000)),
        ('pause', dict(position=1000)),
        ('change_ghost_delay', dict(playback_rate=0.8, ghost_delay=400, seek_step=1500)),
        ('add_annotation', dict(method='hotkey', label='H*L', keys=['H', 'L'], position=4200, ids=[0])),
        ('add_annotation', dict(method='mouse', id=3, label='L*', position=6000)),
        ('edit_annotation', dict(id=0, label='!H*L', before='H*L', after='!H*L', position=4200)),
        ('move_annotation', dict(method='keyboard', id=3, label='L*', position=6100)),
        ('delete_annotation', dict(method='right_click', id=3, label='L*', position=6100)),
        ('tab', dict(backward=False)),
        ('save', dict(transcriptions={'a.wav': []})),
    )
    assert measurement_logs.is_v2(v2)
    v1 = measurement_logs.v2_to_v1(v2)
    assert [row['action'] for row in v1] == [
        'main',
        'ToneSwiperWindow.load_sound_by_index',
        'AudioPlayer.toggle_play_pause_manual',
        'AudioPlayer.increase_ghost_delay',
        'TranscriptionPanel.add_transcription',
        'TextBubbleScene.new_item_from_doubleclick',
        'TextBubble(L*, 0.600000, 3).focusOutEvent',
        'measurement_logs.separator',
        'TextBubble(!H*L, 0.420000, 0).focusOutEvent',
        'TextBubble(L*, 0.610000, 3).register_shift_left_right',
        'TextBubble(L*, 0.610000, 3).contextMenuEvent',
        'tab',
        'ToneSwiperWindow.save',
    ]
    assert v1[3]['result'] == 500  # in ms of playback time, as in version 1
    assert v1[4]['arguments'] == {'time_ms': 0.42, 'text': 'H*L'}  # (sic: relative position)
    assert v1[4]['method'] == 'hotkey'
    assert (v1[8]['before'], v1[8]['after']) == ('H*L', '!H*L')
    assert all('time' in row for row in v1)


def test_version_1_logs_are_recognized():
    assert not measurement_logs.is_v2(rows(('main', dict(arguments={}, result=None))))
