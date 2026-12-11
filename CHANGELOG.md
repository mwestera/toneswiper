# Changelog

## 0.4.0 (2026-12-12)

- Fix: saving to TextGrids no longer damages TextGrids of files that weren't opened in the session.
- Fix: stereo .wav files now play.
- Fix: annotations at exactly 0 ms are no longer dropped.
- Fix: no more growing audio buffer and RubberBand warnings when playing slowed down.
- Fix: `measurements/` is only created with `--measure`.
- Autosave on every switch to another file; files are written atomically.
- Ctrl+C in the terminal closes the app properly (and saves).
- Playback speed, delay and seek step are remembered between sessions.
- ⚙ button: choose a save target (JSON or TextGrid) from within the app; reset settings.
- Warning at startup when annotations won't be saved.
- New command `toneswiper-json2textgrid`.
- Support other audio formats besides .wav (.flac, .mp3, .ogg, ...).
- Window icon on Linux (Wayland) via an automatically installed, hidden desktop entry.
- Audio output via Qt instead of sounddevice: no more need to install PortAudio, and faster pausing, seeking and scrolling.
- Changing playback speed no longer interrupts playback.
- Lower volume while scrolling or holding the seek keys.
- New measurement log format (`--measure`): explicit events with positions in ms and annotation ids (see
  `events.py`); `scripts/analyze_measurements.py` reads both formats.
- Code restructured: ToDI scheme in `todi.py` (no Qt), audio player, panel, window and app in separate modules.
- Tests (`pytest`).
- Downstep also for `L*HL L%` (giving `L*!HL L%`).
- Autosave every 15 seconds (if anything changed).
- Faster spectrogram drawing.
- `--measure` optionally takes a folder, and says where the log is saved.
- Options and audio files can be given in any order (e.g., `toneswiper --textgrid *.wav`).
