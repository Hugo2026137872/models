"""Utilities for automatically teeing stdout to a log file (e.g. output.txt)."""

from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
import sys
from typing import Iterator, Optional, TextIO


class TeeStream:
    """Mirror stdout writes to a log file while skipping in-place \\r progress redraws."""

    def __init__(self, stream: TextIO, log_file: TextIO) -> None:
        self.stream = stream
        self.log_file = log_file

    def write(self, data: str) -> int:
        written = self.stream.write(data)
        self.stream.flush()

        if not data:
            return written

        for chunk in data.splitlines(keepends=True):
            if "\r" in chunk:
                after_cr = chunk.rsplit("\r", 1)[-1]
                if after_cr.endswith("\n") and not chunk.startswith("\r"):
                    self.log_file.write(after_cr)
            else:
                self.log_file.write(chunk)

        self.log_file.flush()
        return written

    def flush(self) -> None:
        self.stream.flush()
        self.log_file.flush()

    def isatty(self) -> bool:
        return hasattr(self.stream, "isatty") and self.stream.isatty()

    def fileno(self) -> int:
        return self.stream.fileno()

    @property
    def encoding(self) -> str:
        return getattr(self.stream, "encoding", "utf-8")


@contextmanager
def tee_output(log_path: Optional[Path], header: Optional[str] = None) -> Iterator[None]:
    """Context manager that appends stdout to ``log_path`` while printing to console."""
    if log_path is None:
        yield
        return

    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    original_stdout = sys.stdout
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with log_path.open("a", encoding="utf-8") as log_file:
        log_file.write(f"\n# === Run started {timestamp} ===\n")
        if header:
            log_file.write(f"# {header}\n")
        log_file.flush()

        sys.stdout = TeeStream(original_stdout, log_file)
        try:
            yield
        finally:
            sys.stdout = original_stdout
            log_file.flush()
