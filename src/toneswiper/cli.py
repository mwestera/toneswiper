"""
Command-line arguments (kept free of Qt).
"""
import os
import sys
import glob
import argparse
import logging

import soundfile

from . import scheme

logger = logging.getLogger('toneswiper')


def expand_globs(files: list[str]) -> list[str]:
    """
    To enable bash-like globbing (e.g., *.wav) in Windows cmd/powershell.
    """
    expanded = []
    for f in files:
        matches = glob.glob(f)
        if matches:
            expanded.extend(matches)
        else:
            expanded.append(f)
    return expanded


def _disambiguate_optional_values(argv: list[str], argparser: argparse.ArgumentParser) -> list[str]:
    """
    For options with an optional value (e.g., --textgrid [tier], --measure [folder]): if what follows is an
    existing file, it is meant as an audio file, not as the option's value (as in 'toneswiper --textgrid *.wav').
    """
    optional_value_actions = {option: action for action in argparser._actions if action.nargs == '?'
                              for option in action.option_strings}
    result = []
    for i, arg in enumerate(argv):
        if arg in optional_value_actions and i + 1 < len(argv) and os.path.isfile(argv[i + 1]):
            arg = f'{optional_value_actions[arg].option_strings[-1]}={optional_value_actions[arg].const}'
        result.append(arg)
    return result


def unwritable(args) -> str | None:
    """
    A message if annotations could not be saved where requested (so as to know before annotating), else None.
    """
    if args.json:
        folder = os.path.dirname(os.path.abspath(args.json))
        if not os.path.isdir(folder):
            return f'cannot save to {args.json}: folder {folder} does not exist.'
        if not os.access(folder, os.W_OK) or (os.path.exists(args.json) and not os.access(args.json, os.W_OK)):
            return f'cannot save to {args.json}: no permission to write there.'
    if args.textgrid:
        for file in args.file:
            folder = os.path.dirname(os.path.abspath(file))
            if not os.access(folder, os.W_OK):
                return f'cannot save TextGrid files next to {file}: no permission to write in {folder}.'
    return None


def parse_args() -> argparse.Namespace:
    """
    Defines and applies argparser, does some error handling, and returns the resulting args.
    """
    argparser = argparse.ArgumentParser(
        description='ToneSwiper is a keyboard-centered app for efficiently transcribing Dutch intonation '
                    'according to the ToDI framework.',
        epilog='For example, navigate to a folder with .wav files, and run: '
               'toneswiper *.wav --textgrid. Happy annotating!')
    argparser.add_argument('file', nargs='+', type=str, metavar='<audio file>', help='One or more audio files (.wav, .flac, .mp3, .ogg, ...)')
    group = argparser.add_mutually_exclusive_group()
    group.add_argument('-t', '--textgrid', type=str, nargs='?', const='ToDI', metavar='tier name', default=None,
                       help='Save annotations to .TextGrid files corresponding in name to the original '
                            'audio files, to a tier with the specified name (default: "ToDI"). '
                            'If such .TextGrid files already exist, will load annotations from the given tier '
                            '(if it exists) and overwrite them.')
    group.add_argument('-j', '--json', type=str, metavar='<JSON file>',
                       help='Save annotations to the specified JSON file; if file '
                            'already exists, will also load from and overwrite it.')
    argparser.add_argument('-s', '--scheme', type=str, metavar='<Python file>', default=None,
                           help='Annotation scheme to use instead of ToDI: a Python file defining the same names as '
                                'todi.py in the toneswiper package (e.g., a modified copy of it).')
    argparser.add_argument('-v', '--verbose', action='store_true',
                           help='To display a rather unsystematic assortment of logging messages for debugging.')
    argparser.add_argument('-m', '--measure', type=str, nargs='?', const='measurements', metavar='folder', default=None,
                           help='To measure annotation speed, hotkey usage, corrections, playback speed, scrolling; '
                                'will be logged to a new, timestamped log file in the given folder (default: '
                                '"measurements" in the current working directory) for each run.')

    args = argparser.parse_intermixed_args(_disambiguate_optional_values(sys.argv[1:], argparser))
    if os.name == "nt":
        args.file = expand_globs(args.file)
    for file in args.file:
        if not os.path.exists(file):
            logger.error(f'error: {file} not found.')
            exit(1)
        try:
            soundfile.info(file)
        except RuntimeError as e:  # soundfile.LibsndfileError
            argparser.print_usage(sys.stderr)
            logger.error(f'error: cannot read {file} as audio ({e}); supported formats include .wav, .flac, .mp3, .ogg.')
            exit(1)
    if args.scheme:
        try:
            scheme.load(args.scheme)
        except Exception as e:  # incl. errors in the scheme's code
            argparser.error(f'invalid scheme: {e}')
    if problem := unwritable(args):
        argparser.error(problem)
    stems = [os.path.splitext(file)[0] for file in args.file]
    if args.textgrid and len(set(stems)) < len(stems):
        logger.error('error: with --textgrid, audio files must have distinct names (e.g., not both a.wav and a.mp3), '
                     'because each is saved to a .TextGrid with the same name.')
        exit(1)

    return args


def setup_logging(verbose: bool) -> None:
    """
    Log messages for the user go to stdout (more of them if verbose).
    """
    logger.setLevel(logging.DEBUG if verbose else logging.INFO)
    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(logging.Formatter('%(name)s: %(message)s'))
    logger.addHandler(stream_handler)
    logger.propagate = False
