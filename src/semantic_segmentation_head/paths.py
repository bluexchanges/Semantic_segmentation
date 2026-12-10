"""Central paths; importing this module never initializes a model."""
import os
from pathlib import Path
ROOT = Path(os.environ.get('SEMANTIC_HEAD_ROOT', Path(__file__).resolve().parents[2])).resolve()
DATA = ROOT / 'data'
SPLITS = DATA / 'splits'
MODELS = ROOT / 'models'
RUN_KIND = os.environ.get('SEMANTIC_HEAD_RUN', 'archived')
if RUN_KIND not in ('archived', 'new'):
    raise ValueError('Unknown run selection')
RUN_ROOT = MODELS if RUN_KIND == 'archived' else MODELS / 'new'
OUTPUT_ROOT = ROOT / 'outputs' if RUN_KIND == 'archived' else ROOT / 'outputs/new'
