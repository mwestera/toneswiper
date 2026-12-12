# Changelog

## Unreleased

- Gestures: accents can't be drawn leftward (against time); leftward drags are only for left boundaries.

## 0.5.0 (2026-12-12)

- Mouse gestures on the spectrogram for annotating (see the help, F1, or `gui/gestures.py`): clicks and vertical drags for accents, horizontal drags for boundaries (rightward for right boundaries, leftward for left ones); left mouse button only, which also suits trackpads.
- Color coding of gesture traces and bubbles (colorblind-friendly): yellow for accents, magenta for %H/%L, blue for H%/L%/%.
- Fix: ⬆⬇⬆➡ gives H*L H% (was H*LH H%, while H*LH is only pre-nuclear).
- Hotkey annotations are placed at the first key press (e.g., H*L at the ⬆), and a right boundary at the last tone key (e.g., L% of H*L L% at the ⬇); previously everything at the last key press.
- Fix: bubbles at the very start or end of a file are no longer cut off. (The yellow cursor line stays within the spectrogram.)
- Tab to a bubble that's out of view seeks to it.
- A double-click's dot/trace is drawn where its first click was (also while the audio scrolls).
- `--scheme <file>`: use another annotation scheme than ToDI (a Python file like `todi.py`, which defines what both keys and mouse gestures mean); the help (F1) shows its labels, also for the gestures.
- Faster switching to the next/previous file: their spectrograms are rendered ahead, in the background.
- Fix: no more error messages when closing the window (Qt's own scrolls during closing were taken for the user's).
- F1 shows and hides the help; Escape also hides it.
- Zoom in/out with Ctrl+mouse wheel (or pinching, on some trackpads); remembered like the playback speed.
- The delay bar fades out after 5 annotations in a row by gesture, and is shown again upon using the keyboard (⚙: or always/never show it).
- The spectrogram takes about 30% of the window's height (at least 200 px), at the top of the window.
- Spectrogram settings common for speech: broadband (5 ms window, up to 5000 Hz, 50 dB range), showing syllables and formants rather than harmonics; the pitch track on a logarithmic scale, within the recording's own (robust) range.
- Fix: saving to an existing JSON file no longer drops the annotations of audio files not opened in the session; annotations in it are also found when running from another folder.
- If saving fails (e.g., no permission, disk full), the app no longer quits: autosave tries again later, and when closing you can retry, cancel, or close without saving.
- When closing with annotations but no save target, you're asked whether to save them.
- Clear messages instead of crashes for unreadable JSON/TextGrid files, or a tier that isn't a point tier; save locations are checked at startup.
- Warnings (e.g., an invalid key sequence or gesture) are also shown in the window's status bar.
- Undo/redo (Ctrl+Z, Ctrl+Shift+Z or Ctrl+Y) of any change to the annotations, per audio file; previously Ctrl+Z only removed the most recent annotation.
- Code: GUI modules in `gui/`; gesture recognition and input together in `gui/gestures.py`, spectrogram rendering and images in `spectrogram.py`, app icon in `app.py`; audio player and output together in `audioplayer.py`; `spectogram` renamed `spectrogram`; more tests; CI workflow.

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
  `measurements.py`); `scripts/analyze_measurements.py` reads both formats.
- Code restructured: ToDI scheme in `todi.py` (no Qt), audio player, panel, window and app in separate modules.
- Tests (`pytest`).
- Downstep also for `L*HL L%` (giving `L*!HL L%`).
- Autosave every 15 seconds (if anything changed).
- Faster spectrogram drawing.
- `--measure` optionally takes a folder, and says where the log is saved.
- Options and audio files can be given in any order (e.g., `toneswiper --textgrid *.wav`).
