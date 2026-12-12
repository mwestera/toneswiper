import logging
import json
import tgt
import os
import sys
import tempfile
import argparse
import soundfile

logger = logging.getLogger('toneswiper')


def audio_duration_ms(path: str) -> int:
    """
    Duration of an audio file in ms, computed the same way as AudioPlayer.duration_ms.
    """
    info = soundfile.info(path)
    return int(info.frames / (info.samplerate / 1000))


def textgrid_path_for(wav_path: str) -> str:
    """
    The .TextGrid path corresponding to an audio file path (only the extension is replaced).
    """
    return os.path.splitext(wav_path)[0] + '.TextGrid'


class _atomic_path:
    """
    Context manager yielding a temporary path next to `path`; on success it replaces `path`,
    so that a crash halfway through writing can never leave a truncated file behind.
    """
    def __init__(self, path):
        self.path = path

    def __enter__(self):
        fd, self.tmp_path = tempfile.mkstemp(dir=os.path.dirname(os.path.abspath(self.path)),
                                             prefix='.' + os.path.basename(self.path) + '.', suffix='.tmp')
        os.close(fd)
        return self.tmp_path

    def __exit__(self, exc_type, exc, tb):
        if exc_type is None:
            os.replace(self.tmp_path, self.path)
        elif os.path.exists(self.tmp_path):
            os.remove(self.tmp_path)
        return False


def textgrid_has_tier(textgrid_path: str, tier: str) -> bool:
    return os.path.exists(textgrid_path) and tgt.io.read_textgrid(textgrid_path).has_tier(tier)


class AnnotationFileError(Exception):
    """
    An existing file with annotations that cannot be used (with a message for the user).
    """


def load_from_json(path):
    """
    Loads annotations from json: a dictionary from audio file paths to lists of [time_ms, label] pairs.
    """
    try:
        with open(path, 'r') as file:
            from_json = json.load(file)
    except json.JSONDecodeError as e:
        raise AnnotationFileError(f'{path} is not a valid JSON file ({e}). Fix or remove it, or save elsewhere.')
    except (OSError, UnicodeDecodeError) as e:
        raise AnnotationFileError(f'Cannot read {path}: {e}')
    if not isinstance(from_json, dict) or not all(isinstance(value, list) for value in from_json.values()):
        raise AnnotationFileError(f'{path} does not contain ToneSwiper annotations. Save elsewhere.')
    logger.warning(f'Loaded annotations from "{path}"; it will be updated.')
    return from_json


def match_json_entries(from_json: dict, audio_paths: list[str], json_path: str) -> tuple[list[list], dict]:
    """
    For each audio path, its annotations in from_json: under the same path, the same absolute path (relative to the
    working directory or to the json file), or else the same file name, if unambiguous. Returns these, and the
    entries that match none of the audio paths (to be kept when saving).
    """
    unmatched = dict(from_json)
    json_dir = os.path.dirname(os.path.abspath(json_path))

    def absolute_paths(key):
        return {os.path.abspath(key), os.path.abspath(os.path.join(json_dir, key))}

    transcriptions = []
    for audio_path in audio_paths:
        key = audio_path if audio_path in unmatched else None
        if key is None:
            key = next((k for k in unmatched if os.path.abspath(audio_path) in absolute_paths(k)), None)
        if key is None:
            same_name = [k for k in unmatched if os.path.basename(k) == os.path.basename(audio_path)]
            key = same_name[0] if len(same_name) == 1 else None
        transcriptions.append(unmatched.pop(key) if key is not None else [])
    if from_json and len(unmatched) == len(from_json):
        logger.warning(f'None of the annotations in "{json_path}" are for these audio files; '
                       f'they are kept in the file, but not shown.')
    return transcriptions, unmatched


def write_to_json(data, to_file):
    """
    Write a dictionary mapping wav filenames to transcriptions (lists of pairs).
    If to_file is None, prints to stdout.
    """
    if to_file is not None:
        with _atomic_path(to_file) as tmp_path:
            with open(tmp_path, 'w') as file:
                file.write(json.dumps(data))
    else:
        print(json.dumps(data))


def load_from_textgrids(wav_paths: list[str], tier: str) -> dict[str, list[tuple[float,str]]]:
    """
    For a series of .wav file paths, looks for corresponding .TextGrid files.
    Loads annotations from the provided point tier if they exist.
    Returns a dictionary from wav filenames to list of time-stamped annotations (float, str) pairs.
    """
    from_textgrids = {}
    will_be_modified = False
    for wavfile in wav_paths:
        textgrid_path = textgrid_path_for(wavfile)
        if not os.path.exists(textgrid_path):
            from_textgrids[wavfile] = []
            logger.warning(f'No existing textgrid found for "{wavfile}"; will be created.')
            continue
        try:
            textgrid = tgt.io.read_textgrid(textgrid_path)
        except Exception as e:  # tgt raises various errors for malformed files
            raise AnnotationFileError(f'Cannot read {textgrid_path}: {e}')
        if not textgrid.has_tier(tier):
            from_textgrids[wavfile] = []
            continue
        point_tier = textgrid.get_tier_by_name(tier)
        if not isinstance(point_tier, tgt.core.PointTier):
            raise AnnotationFileError(f'Tier "{tier}" in {textgrid_path} is not a point tier, as needed for '
                                      f'ToneSwiper\'s annotations. Choose another tier name: --textgrid <name>.')
        will_be_modified = True
        transcription = [(p.time * 1000, p.text) for p in point_tier.points]
        from_textgrids[wavfile] = transcription
    if will_be_modified:
        logger.warning(f'Loaded from existing textgrids; existing tier "{tier}" will be modified.')
    return from_textgrids


def write_to_textgrids(transcriptions, wav_paths, durations_ms, tier_name):
    for wavfile_path, transcription in zip(wav_paths, transcriptions):
        textgrid_path = textgrid_path_for(wavfile_path)
        basename = os.path.splitext(os.path.basename(textgrid_path))[0]
        if os.path.exists(textgrid_path):
            textgrid = tgt.io.read_textgrid(textgrid_path)
            if textgrid.has_tier(tier_name):
                textgrid.delete_tier(tier_name)
        else:
            textgrid = tgt.core.TextGrid(basename)
        points = [tgt.core.Point(time/1000, text) for time, text in transcription]
        textgrid.add_tier(tgt.core.PointTier(start_time=0, end_time=durations_ms[wavfile_path]/1000,
                                             name=tier_name, objects=points))
        with _atomic_path(textgrid_path) as tmp_path:
            tgt.write_to_file(textgrid, tmp_path, format='long')


def json_to_textgrids_main():
    """
    Command-line tool: writes the annotations in a ToneSwiper .json file to .TextGrid files (one per audio file).
    """
    parser = argparse.ArgumentParser(description='Convert a ToneSwiper .json file to .TextGrid files, one per '
                                                 'audio file (with the same name, next to it).')
    parser.add_argument('json', metavar='<JSON file>', help='As saved by toneswiper --json.')
    parser.add_argument('-t', '--tier', default='ToDI', help='Tier name to write to (default: "ToDI").')
    parser.add_argument('-f', '--force', action='store_true', help='Overwrite the tier where it already exists.')
    args = parser.parse_args()

    with open(args.json) as file:
        annotations = json.load(file)

    # Audio paths in the json are relative to where toneswiper was run; try there, then next to the json file.
    wav_paths, missing = [], []
    for key in annotations:
        candidates = [key, os.path.join(os.path.dirname(args.json), key)]
        found = next((path for path in candidates if os.path.exists(path)), None)
        (wav_paths if found else missing).append(found or key)
    if missing:
        sys.exit('error: audio files not found (run from the folder where you ran toneswiper):\n  ' + '\n  '.join(missing))

    existing = [textgrid_path_for(path) for path in wav_paths if textgrid_has_tier(textgrid_path_for(path), args.tier)]
    if existing and not args.force:
        sys.exit(f'error: tier "{args.tier}" already exists in:\n  ' + '\n  '.join(existing) +
                 '\nUse --force to overwrite it, or --tier to choose another name.')

    write_to_textgrids(list(annotations.values()), wav_paths,
                       {path: audio_duration_ms(path) for path in wav_paths}, args.tier)
    print(f'Wrote tier "{args.tier}" to {len(wav_paths)} TextGrid file(s).')
