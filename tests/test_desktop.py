import pytest

try:
    from toneswiper import app as desktop  # (the icon and desktop entry are part of app.py)
except ImportError:  # no Qt
    pytest.skip('needs PyQt6', allow_module_level=True)


def test_install_desktop_entry(tmp_path, monkeypatch):
    monkeypatch.setenv('XDG_DATA_HOME', str(tmp_path))
    desktop.install_desktop_entry()
    entry = (tmp_path / 'applications' / f'{desktop.DESKTOP_FILE_NAME}.desktop').read_text()
    icon = tmp_path / 'icons' / 'hicolor' / '256x256' / 'apps' / f'{desktop.DESKTOP_FILE_NAME}.png'
    assert icon.read_bytes()[:4] == b'\x89PNG'
    assert f'Icon={icon}' in entry and 'NoDisplay=true' in entry
    modified = icon.stat().st_mtime_ns
    desktop.install_desktop_entry()  # unchanged: not rewritten
    assert icon.stat().st_mtime_ns == modified
