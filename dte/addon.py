"""The Blender sidebar add-on, written with this checkout as its default repository."""

from pathlib import Path

from .config import REPO

SOURCE = Path(__file__).with_name("blender_addon.py")


def write(out, repo=REPO):
    text = SOURCE.read_text()
    text = text.replace('REPO_DEFAULT = ""', f"REPO_DEFAULT = {str(Path(repo).resolve())!r}", 1)
    out = Path(out).resolve()
    out.write_text(text)
    return out
