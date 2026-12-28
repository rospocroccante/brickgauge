"""What a person sees during a flight, and what is kept of it."""

import logging
import os
import pathlib
import shutil
import subprocess
import sys
from contextlib import contextmanager

log = logging.getLogger(__name__)


class Terminal:
    """One line that rewrites itself."""

    def __init__(self):
        self._shown = ""

    def show(self, says: str, *more: str):
        """Into a file goes only what the pilot says, once."""
        live = sys.stdout.isatty()
        text = " | ".join(filter(None, [says, *more])) if live else says
        if text == self._shown:
            return
        self._shown = text
        if live:
            width = shutil.get_terminal_size().columns - 1
            print(f"\r{text[:width]}\x1b[K", end="", flush=True)
        else:
            print(text, flush=True)

    def say(self, text: str):
        """A line that stays."""
        log.info("said: %s", text)
        print(f"\r\x1b[K{text}" if sys.stdout.isatty() else text, flush=True)
        self._shown = ""


@contextmanager
def logging_to(path: pathlib.Path):
    logger, handler = logging.getLogger("brickgauge"), logging.FileHandler(path)
    handler.setFormatter(logging.Formatter("%(asctime)s %(message)s"))
    level = logger.level
    logger.addHandler(handler)
    logger.setLevel(logging.DEBUG)
    try:
        yield
    finally:
        logger.setLevel(level)
        logger.removeHandler(handler)
        handler.close()


@contextmanager
def awake():
    """Nobody touches the Mac during a flight; without this it may go to sleep."""
    command = ["caffeinate", "-i", "-w", str(os.getpid())]
    waker = subprocess.Popen(command) if shutil.which("caffeinate") else None
    try:
        yield
    finally:
        if waker:
            waker.terminate()
            waker.wait()
