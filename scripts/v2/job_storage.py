"""Exclusive local access to an engine bundle during generation or rendering."""
from contextlib import contextmanager
import fcntl
import os
from pathlib import Path


@contextmanager
def exclusive(folder: Path | None):
    if folder is None:
        yield
        return
    if folder.is_symlink():
        raise ValueError(f"refusing a symlinked job directory: {folder}")
    folder.mkdir(parents=True, exist_ok=True)
    fd = os.open(folder, os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not os.path.samestat(os.fstat(fd), folder.stat()):
            raise BlockingIOError(f"job directory replaced: {folder}")
        yield
    finally:
        os.close(fd)
