"""Add the unchanged AK project to sys.path; this extension lives under runs/."""
import os
import sys
from pathlib import Path

PROJECT = Path(os.environ.get('AK_PROJECT_ROOT', Path(__file__).resolve().parents[3])).resolve()
STAGE = Path(__file__).resolve().parents[1]
if not (PROJECT / 'akseverity/models.py').is_file():
    raise RuntimeError('Extract this package inside /home/salim/Ak, preserving runs/paper_stage_v1/code/.')
sys.path.insert(0, str(PROJECT))

