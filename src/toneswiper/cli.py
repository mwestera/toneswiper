"""
Command-line arguments (kept free of Qt).
"""
import os
import sys
import glob
import argparse
import logging

import soundfile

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
    argparser.add_argument('-v', '--verbose', action='store_true',
                           help='To display a rather unsystematic assortment of logging messages for debugging.')
    argparser.add_argument('-m', '--measure', action='store_true',
                           help='To measure annotation speed, hotkey usage, corrections, playback speed, scrolling; '
                                'will be logged to a new, timestamped log file in the current working directory for each run.')

    args = argparser.parse_args()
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
