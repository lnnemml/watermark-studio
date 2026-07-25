"""SettingsDialog — edit the user-facing settings (D14).

A small form over the handful of settings a user actually needs to change:
ProPainter path, output directory, VRAM preset, feather width, and the output
name template. Reads :func:`config.load` on open and writes :func:`config.save`
on OK/Apply. Deliberately omits ``propainter_python`` (empty = auto-detect is
correct after venv consolidation, L13) and ``presets_dir`` (no reason to move).
"""

from __future__ import annotations

from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLineEdit,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

import config

# VRAM preset labels ↔ config keys. Order fixes the combo layout.
_VRAM_CHOICES: list[tuple[str, str]] = [
    ("4 GB safe (default)", "4gb_safe"),
    ("8 GB+", "8gb_plus"),
    ("CPU only", "cpu_only"),
]


class SettingsDialog(QDialog):
    """Form dialog for the user-editable settings (OK / Cancel / Apply)."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Settings")
        self.setMinimumWidth(520)

        self._settings = config.load()

        layout = QVBoxLayout(self)
        form = QFormLayout()
        layout.addLayout(form)

        # ProPainter path (folder) + Browse.
        self._propainter_edit = QLineEdit()
        form.addRow(
            "ProPainter path:",
            self._path_row(self._propainter_edit, "Select ProPainter folder"),
        )

        # Output directory (folder) + Browse.
        self._output_edit = QLineEdit()
        form.addRow(
            "Output directory:",
            self._path_row(self._output_edit, "Select output folder"),
        )

        # VRAM preset.
        self._vram_combo = QComboBox()
        for label, key in _VRAM_CHOICES:
            self._vram_combo.addItem(label, key)
        form.addRow("VRAM preset:", self._vram_combo)

        # Feather pixels.
        self._feather_spin = QSpinBox()
        self._feather_spin.setRange(0, 50)
        self._feather_spin.setToolTip("Soft blend edge around the mask (pixels)")
        form.addRow("Feather pixels:", self._feather_spin)

        # Output name template.
        self._template_edit = QLineEdit()
        self._template_edit.setToolTip(
            "Output filename (no extension). Variables: {stem} = input name, "
            "{date} = YYYY-MM-DD, {time} = HHMMSS."
        )
        form.addRow("Output name:", self._template_edit)

        # OK / Cancel / Apply.
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok
            | QDialogButtonBox.StandardButton.Cancel
            | QDialogButtonBox.StandardButton.Apply
        )
        buttons.accepted.connect(self._on_ok)
        buttons.rejected.connect(self.reject)
        buttons.button(QDialogButtonBox.StandardButton.Apply).clicked.connect(
            self._apply
        )
        layout.addWidget(buttons)

        self._load_into_form()

    # --- Widget helpers --------------------------------------------------

    def _path_row(self, edit: QLineEdit, caption: str) -> QWidget:
        """An edit + Browse button that picks a directory into ``edit``."""
        container = QWidget()
        row = QHBoxLayout(container)
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(edit, stretch=1)
        browse = QPushButton("Browse...")
        browse.clicked.connect(lambda: self._browse_into(edit, caption))
        row.addWidget(browse)
        return container

    def _browse_into(self, edit: QLineEdit, caption: str) -> None:
        chosen = QFileDialog.getExistingDirectory(self, caption, edit.text())
        if chosen:
            edit.setText(chosen)

    # --- Load / save -----------------------------------------------------

    def _load_into_form(self) -> None:
        """Populate widgets from ``self._settings``."""
        self._propainter_edit.setText(self._settings.get("propainter_path", ""))
        self._output_edit.setText(self._settings.get("output_dir", ""))

        key = self._settings.get("vram_preset", "4gb_safe")
        index = self._vram_combo.findData(key)
        self._vram_combo.setCurrentIndex(index if index >= 0 else 0)

        self._feather_spin.setValue(int(self._settings.get("feather_px", 12)))
        self._template_edit.setText(
            self._settings.get("output_template", "{stem}_clean")
        )

    def _collect(self) -> dict:
        """Return ``self._settings`` updated with the current form values."""
        template = self._template_edit.text().strip() or "{stem}_clean"
        updated = dict(self._settings)
        updated.update(
            {
                "propainter_path": self._propainter_edit.text().strip(),
                "output_dir": self._output_edit.text().strip(),
                "vram_preset": self._vram_combo.currentData(),
                "feather_px": self._feather_spin.value(),
                "output_template": template,
            }
        )
        return updated

    def _apply(self) -> None:
        """Persist the form to disk without closing."""
        self._settings = self._collect()
        config.save(self._settings)

    def _on_ok(self) -> None:
        self._apply()
        self.accept()
