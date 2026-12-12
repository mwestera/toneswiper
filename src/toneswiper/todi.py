"""
The ToDI transcription scheme: which keys and mouse gestures produce which symbols, and how a sequence of symbols
becomes a ToDI label.
Free of Qt, so that another ToBI/ToDI-like scheme can be swapped in by providing a module with the same names.

Symbols: 'H' and 'L' (tones, in order of pressing), '<' and '>' (left/right boundary), '\\' (chant),
'!' (downstep) and '?' (uncertain). The latter two are modifiers: they are held down along with other keys,
and do not themselves determine the time of an annotation.
"""

KEY_SYMBOLS = {  # Qt key names (as in Qt.Key) -> symbol
    'Key_Up': 'H',
    'Key_Down': 'L',
    'Key_Left': '<',
    'Key_Right': '>',
    'Key_Slash': '\\',
    'Key_Backslash': '\\',
    'Key_Control': '!',
    'Key_Shift': '?',
}

MODIFIER_SYMBOLS = {'!', '?'}

GESTURE_SYMBOLS = {  # mouse gestures on the spectrogram (shapes, see gui/gestures.py) -> symbols, as with the keys
    'click_high': ['H'],
    'click_low': ['L'],
    'drag_up': ['L', 'H'],
    'drag_down': ['H', 'L'],
    'drag_low_high_low': ['L', 'H', 'L'],
    'drag_high_low_high': ['H', 'L', 'H'],
    'hold_drag_down': ['H', '\\'],  # vocative chant
    'drag_right_high': ['H', '>'],
    'drag_right_middle': ['>'],
    'drag_right_low': ['L', '>'],
    'drag_left_high': ['<', 'H'],
    'drag_left_low': ['<', 'L'],
    # (no 'drag_left_middle': there's no left %)
}

LABELS = {  # 'proto-transcription' -> ToDI label
    'LH': 'L*H',
    'HL': 'H*L',
    'HL>': 'H*L L%',
    'LH>': 'L*H H%',
    'LHL': 'L*HL',  # 'delayed' H*L
    'HLL': 'L*HL',  # ditto, but sloppily pressed
    'HLH': 'H*LH',  # fall-rise accent, only pre-nuclear
    'LHH': 'H*LH',  # ditto, but sloppily pressed
    'LHL>': 'L*HL L%',
    'HLL>': 'L*HL L%',
    'HLH>': 'H*L H%',  # nuclear fall-rise (H*LH being only pre-nuclear)
    'LHH>': 'H*L H%',  # ditto, but sloppily pressed
    'H>': 'H%',
    'L>': 'L%',
    '<H': '%H',
    '<HL': '%HL',  # 'falling pre-head'
    '<L': '%L',
    '>': '%',
    'H': 'H*',
    'L': 'L*',
    'H\\': 'H*!H',  # vocative chaaaahaaant
}


def transcribe(symbols: list[str]) -> str:
    """
    Turns a sequence of symbols (see module docstring) into a ToDI label.
    Raises ValueError if the sequence does not correspond to one.
    """
    proto = ''.join(s for s in symbols if s in 'HL')
    if '\\' in symbols:
        proto += '\\'
    if '>' in symbols:
        proto += '>'
    if '<' in symbols:
        proto = '<' + proto

    try:
        label = LABELS[proto]
    except KeyError:
        raise ValueError(f'Not a valid key sequence: {" ".join(symbols)}') from None

    if '!' in symbols:
        if label.startswith('L*HL'):  # incl. 'L*HL L%'
            label = label.replace('L*HL', 'L*!HL', 1)
        else:
            label = label.replace('H*', '!H*')
    if '?' in symbols:
        label += '?'
    return label


def category(label: str) -> str | None:
    """
    For color-coding: 'left_boundary' (%H, %L, %HL), 'right_boundary' (H%, L%, %) or 'accent' (with '*'), the first
    that applies to any part of the label (e.g., 'H*L H%' counts as a right boundary); None for anything else.
    """
    parts = [part.rstrip('?') for part in label.split()]
    if any(part.startswith('%') and len(part) > 1 for part in parts):
        return 'left_boundary'
    if any(part.endswith('%') for part in parts):
        return 'right_boundary'
    if any('*' in part for part in parts):
        return 'accent'
    return None


def align(label: str, key_times: list[tuple[str, float]]) -> list[tuple[str, float]]:
    """
    Times for the parts of a label (split on spaces), given the times at which its (non-modifier) keys were pressed:
    right boundaries at the last tone key (e.g., L% of H*L L% at the ⬇), everything else at the first key (e.g., the
    starred tone of an accent, H* of H*L at the ⬆).
    """
    tone_times = [time for symbol, time in key_times if symbol in 'HL']
    first = key_times[0][1]
    last_tone = tone_times[-1] if tone_times else key_times[-1][1]
    return [(part, last_tone if category(part) == 'right_boundary' else first) for part in label.split()]


HELP_HTML = ("<h2>👂 ToDI commands</h2>"
             "<ul>"
             "<li><b>⬅:</b> left boundary (combine with ⬆/⬇ for high/low boundary)."
             "<li><b>➡:</b> right boundary (combine with ⬆/⬇/neither for high/low/level boundary)."
             "<li><b>⬆:</b> high tone; renders as H* if first tone in non-boundary sequence."
             "<li><b>⬇:</b> low tone; renders as L* if first tone in non-boundary sequence."
             "<li><b>Control:</b> when combined with H*, results in downstep !H*."
             "<li><b>(Back)slash (/, \\):</b> when combined with H*, makes vocative chant H*!H."
             "<li><b>Shift:</b> marks the current transcription as uncertain by appending '?'."
             "</ul>")
