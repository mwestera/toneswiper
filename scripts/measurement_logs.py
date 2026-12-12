"""
Translates measurement logs of the current format (version 2, see toneswiper/measurements.py) into rows of the
version 1 format (method names and arguments; ToneSwiper <= 0.3.3), which analyze_measurements.py expects.
Rows are dicts as read from the log, i.e., including "time"; events without a version 1 counterpart are kept as is
(the analysis ignores them).
"""


def is_v2(rows: list[dict]) -> bool:
    return bool(rows) and rows[0]['action'] == 'start' and rows[0].get('log_version', 0) >= 2


def v2_to_v1(rows: list[dict]) -> list[dict]:
    duration = None
    playback_rate = 1.0
    v1_rows = []
    for row in rows:
        action = row['action']
        new = None
        if action == 'start':
            new = {'action': 'main', 'arguments': row['arguments'], 'result': None}
        elif action == 'load_sound':
            duration = row['duration']
            new = {'action': 'ToneSwiperWindow.load_sound_by_index', 'arguments': {},
                   'result': {'path': row['path'], 'duration': row['duration'], 'framerate': row['framerate']}}
        elif action in ('play', 'pause'):
            new = {'action': 'AudioPlayer.toggle_play_pause_manual', 'result': row['position']}
        elif action == 'seek':
            name = {'forward': 'AudioPlayer.seek_forward',
                    'backward': 'AudioPlayer.seek_backward',
                    'home': 'AudioPlayer.seek_home',
                    'end': 'AudioPlayer.seek_end',
                    'scroll': 'TranscriptionPanel.manualScrollContentsBy',
                    'wheel': 'TranscriptionPanel.manualScrollContentsBy',
                    'center': 'TranscriptionPanel.manualCenterOn',
                    'scrollbar': 'TranscriptionPanel.scroll_bar_interceptor',
                    'last_annotation': 'ToneSwiperWindow.register_go_to_last_annotation',
                    'tab': 'TranscriptionPanel.tab_to_bubble'}[row['method']]
            new = {'action': name, 'result': row['position']}
        elif action == 'change_playback_rate':
            playback_rate = row['playback_rate']
            new = {'action': 'AudioPlayer.increase_playback_rate', 'result': playback_rate}
        elif action == 'change_ghost_delay':
            # version 1 logged the delay in ms of playback time, i.e., divided by the playback rate
            new = {'action': 'AudioPlayer.increase_ghost_delay', 'result': row['ghost_delay'] / row['playback_rate']}
        elif action == 'change_seek_step':
            new = {'action': 'AudioPlayer.increase_seek_step', 'result': row['seek_step']}
        elif action == 'add_annotation' and row['method'] in ('hotkey', 'gesture'):  # (version 1 had no gestures)
            new = {'action': 'TranscriptionPanel.add_transcription', 'method': row['method'],
                   'arguments': {'time_ms': row['position'] / duration, 'text': row['label']}}  # (sic: relative)
        elif action == 'add_annotation':  # mouse: in version 1, a double-click followed by editing the new bubble
            v1_rows.append({'time': row['time'], 'action': 'TextBubbleScene.new_item_from_doubleclick',
                            'arguments': {}, 'result': None})
            v1_rows.append({'time': row['time'], 'action': _bubble(row['label'], row, duration, 'focusOutEvent'),
                            'arguments': {}, 'result': None,
                            'before': '', 'after': row['label'], 'rel_x': row['position'] / duration})
            # Separator: merge_adjacent_actions would otherwise also merge a directly following edit of another
            # bubble into this addition (in version 1 logs, other rows usually came in between).
            new = {'action': 'measurement_logs.separator'}
        elif action == 'edit_annotation' or (action == 'delete_annotation' and row['method'] == 'edit'):
            after = row.get('after', '')
            new = {'action': _bubble(after, row, duration, 'focusOutEvent'),
                   'before': row.get('before', row['label']), 'after': after, 'rel_x': row['position'] / duration}
        elif action == 'move_annotation':
            method = 'register_mouse_move' if row['method'] == 'mouse' else 'register_shift_left_right'
            new = {'action': _bubble(row['label'], row, duration, method)}
        elif action == 'delete_annotation':  # right click
            new = {'action': _bubble(row['label'], row, duration, 'contextMenuEvent')}
        elif action == 'undo':
            new = {'action': 'TranscriptionPanel.remove_last_annotation'}
        elif action == 'remove_all':
            new = {'action': 'TranscriptionPanel.remove_all_annotations'}
        elif action == 'save':
            new = {'action': 'ToneSwiperWindow.save', 'result': row['transcriptions']}
        elif action == 'split_annotation':
            continue
        v1_rows.append(dict(row) if new is None else {'time': row['time'], 'arguments': {}, 'result': None, **new})
    return v1_rows


def _bubble(label: str, row: dict, duration: float, method: str) -> str:
    """
    Version 1 action name for a method of a TextBubble, as matched by analyze_measurements.BUBBLE_REGEX.
    """
    return f'TextBubble({label}, {row["position"] / duration:.6f}, {row["id"]}).{method}'
