"""Atomic experiment output, provenance, checkpoints, and figure compilation."""

import importlib.metadata
import json
import os
import platform
import shutil
import subprocess
import tempfile

from pathlib import Path


SCHEMA_VERSION = 2


def atomic_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}.", delete=False) as handle:
        temporary = Path(handle.name)
        try:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise

    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def atomic_json(path: Path, data: object) -> None:
    atomic_text(path, json.dumps(data, indent=2, sort_keys=True) + "\n")


def provenance(settings: dict) -> dict:
    versions = {}

    for name in ("PyYAML", "numpy", "scipy"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None

    return {
        "schema_version": SCHEMA_VERSION,
        "settings": settings,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "dependencies": versions,
    }


class Checkpoint:
    """Save completed work and resume with matching metadata."""

    def __init__(self, path: Path, metadata: dict, resume: bool):
        self.path = path
        self.data = {"metadata": metadata, "complete": False, "rows": {}}
        if resume:
            if not path.exists():
                raise ValueError(f"No checkpoint to resume: {path}")

            self.data = json.loads(path.read_text())
            if self.data["metadata"] != metadata:
                raise ValueError(f"Checkpoint metadata differs from this run: {path}")

        self.data["complete"] = False
        atomic_json(path, self.data)

    def get(self, key: str):
        return self.data["rows"].get(key)

    def save(self, key: str, row: object) -> None:
        self.data["rows"][key] = row
        atomic_json(self.path, self.data)

    def finish(self) -> None:
        self.data["complete"] = True
        atomic_json(self.path, self.data)


def compile_figure(path: Path, *, pdf: bool = True) -> None:
    """Compile a figure PDF and keep the log on failure."""
    target = path.with_suffix(".pdf")
    if not pdf:
        target.unlink(missing_ok=True)
        return

    if not shutil.which("pdflatex"):
        target.unlink(missing_ok=True)
        raise RuntimeError("pdflatex is required for figures. Install TeX or use --no-pdf")

    with tempfile.TemporaryDirectory(prefix="recirc-tex-") as directory:
        result = subprocess.run(
            ["pdflatex", "-interaction=nonstopmode", "-halt-on-error",
             f"-output-directory={directory}", str(path.resolve())],
            cwd=path.parent, capture_output=True, text=True, check=False,
        )
        compiled = Path(directory) / target.name
        if result.returncode or not compiled.exists():
            target.unlink(missing_ok=True)
            log = Path(directory) / path.with_suffix(".log").name
            atomic_text(path.with_suffix(".log"), log.read_text(errors="replace") if log.exists() else result.stdout + result.stderr)
            raise RuntimeError(f"Figure compilation failed: {path} (see {path.with_suffix('.log')})")
        # Stage beside the target to allow replacement across filesystems.
        with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as handle:
            stage = Path(handle.name)
        try:
            shutil.copyfile(compiled, stage)
            stage.replace(target)
        finally:
            stage.unlink(missing_ok=True)
        path.with_suffix(".log").unlink(missing_ok=True)
