import os

from brickgauge import terminal


def test_the_line_rewrites_itself(monkeypatch, capsys):
    monkeypatch.setattr(terminal.sys.stdout, "isatty", lambda: True, raising=False)
    monkeypatch.setattr(terminal.shutil, "get_terminal_size", lambda: os.terminal_size((30, 20)))
    line = terminal.Terminal()
    line.show("Photo 1 of 4", "battery 88 %", "2.0 m from the wall", "0 photos")
    line.show("Photo 1 of 4", "battery 88 %", "2.0 m from the wall", "0 photos")
    assert capsys.readouterr().out == "\rPhoto 1 of 4 | battery 88 % |\x1b[K"


def test_a_file_gets_only_what_changed(capsys):
    line = terminal.Terminal()
    for photos in range(3):
        line.show("Photo 1 of 4", f"{photos} photos")
    line.say("Done")
    assert capsys.readouterr().out == "Photo 1 of 4\nDone\n"
