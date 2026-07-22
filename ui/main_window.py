"""Main application window for Watermark Studio.

This is the only Qt-importing layer per project convention. At step A1 the
window is intentionally empty — widgets arrive in later roadmap steps.
"""

from __future__ import annotations

from PySide6.QtWidgets import QMainWindow


class MainWindow(QMainWindow):
    """Top-level window. Currently just a titled, minimum-sized shell."""

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Watermark Studio")
        self.setMinimumSize(900, 600)
