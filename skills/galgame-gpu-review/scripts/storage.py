"""User-owned private data, independent of the installed Skill and current project."""
import os
import json
from pathlib import Path

CODEX=Path(os.environ.get('CODEX_HOME') or Path.home()/'.codex').expanduser()
SETTINGS=CODEX/'galgame-gpu-review.json'

def location():
    path=os.environ.get("VN_GPU_HOME")
    if not path and SETTINGS.is_file():
        path=json.loads(SETTINGS.read_text('utf-8-sig'))['data_dir']
    folder=Path(path).expanduser() if path else CODEX/'local-data'/'galgame-gpu-review'
    if not folder.is_absolute():
        raise ValueError("Use an absolute private path for VN_GPU_HOME or data_dir")
    return folder.resolve()

DATA=location()
