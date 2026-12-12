"""
Logging of annotator behaviour (only with --measure), for studying annotation speed, hotkey usage etc.
Each line of the log file is '[timestamp] {json}', where the json has an "action" plus action-specific fields.
Times and positions are in ms (in the original audio, i.e., regardless of playback rate). Annotations have an
"id" that stays the same while they are moved or edited.

Version 2 of this format replaces the version 1 logs (method names and arguments; ToneSwiper <= 0.3.3).
"""
import json
import logging
from datetime import datetime
from pathlib import Path

LOG_VERSION = 2

_logger = logging.getLogger('measurer')
_logger.propagate = False
_logger.setLevel(logging.CRITICAL + 1)  # silent unless enabled


def setup(enabled: bool, arguments: dict, log_dir: str = 'measurements') -> None:
    """
    If enabled, starts a new timestamped log file in log_dir, beginning with a 'start' event.
    """
    if not enabled:
        return
    path = Path(log_dir)
    path.mkdir(parents=True, exist_ok=True)
    log_file = path / f'{datetime.now().strftime("%Y%m%d_%H%M%S")}.log'
    handler = logging.FileHandler(log_file)
    handler.setFormatter(logging.Formatter('[%(asctime)s] %(message)s'))
    _logger.addHandler(handler)
    _logger.setLevel(logging.INFO)
    log('start', log_version=LOG_VERSION, arguments=arguments)
    logging.getLogger('toneswiper').info(f'Measuring annotator behaviour; saving to {log_file.resolve()}')


def log(action: str, **fields) -> None:
    if _logger.isEnabledFor(logging.INFO):
        _logger.info(json.dumps({'action': action, **fields}, default=str))
