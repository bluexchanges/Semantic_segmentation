"""Organized runtime provenance and separately locked new A/B runs."""
import copy
import hashlib
import json
from pathlib import Path
from .paths import ROOT, RUN_ROOT, RUN_KIND

def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))

def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()

def source_digest():
    h = hashlib.sha256()
    for path in sorted((ROOT / 'src').rglob('*.py')) + [ROOT / 'run.py']:
        h.update(path.relative_to(ROOT).as_posix().encode() + path.read_bytes())
    return h.hexdigest()

def verify_layout():
    record = read(ROOT / 'provenance/layout_migration.json')
    if source_digest() != record['organized_runtime_sha256']:
        raise ValueError('Organized source differs from the migration record; archived execution requires a reviewed migration')
    if digest(ROOT / 'configs/archived/experiment.lock.json') != record['original_experiment_lock_sha256']:
        raise ValueError('Original training lock changed')
    return record

def lock_path(root=RUN_ROOT):
    return ROOT / 'configs/archived/experiment.lock.json' if Path(root) == ROOT / 'models' else Path(root) / 'experiment.lock.json'

def protocol_hashes():
    from .pretrained import verify_assets, MODEL_PATH
    verify_assets()
    if RUN_KIND == 'archived':
        verify_layout()
        # Original checkpoint provenance, not a hash claim about adapted code.
        return {k: v for k, v in read(lock_path())['source_hashes'].items()
                if k not in ('data', 'train', 'val', 'test')}
    return dict(organized_code=source_digest(), pretrained=digest(MODEL_PATH),
                official_assets=digest(MODEL_PATH.parent / 'manifest.json'))

def make_config(mode, manifest):
    from fpn_experiment.runtime import environment
    cfg = copy.deepcopy(read(ROOT / 'configs/archived/experiment.lock.json')['config'])
    cfg.update(mode=mode, seed=42)
    if RUN_KIND == 'new':
        cfg['environment'] = environment('cpu')
    if cfg['train_count'] != manifest['actual_train_count']:
        raise ValueError('Training image count changed')
    return cfg

def full_hashes(manifest):
    return dict(protocol_hashes(), data=manifest['selected_data_sha256'], **manifest['split_hashes'])

def prepare():
    if RUN_KIND != 'new':
        raise ValueError('prepare applies only to new runs')
    from .data import native
    from fpn_experiment.runtime import configure
    from fpn_experiment.io import json_write
    verify_layout()
    configure('cpu', 42)
    _, _, manifest = native.verify_prepared()
    cfg = make_config('head_only', manifest)
    candidate = dict(config={k: v for k, v in cfg.items() if k not in ('mode', 'seed')},
                     source_hashes=full_hashes(manifest))
    if lock_path().exists():
        if read(lock_path()) != candidate:
            raise ValueError('Existing new-run lock differs; it was not overwritten')
    else:
        json_write(lock_path(), candidate)
        json_write(RUN_ROOT / 'provenance.json', dict(kind='new run with organized source and current environment',
            original_lock_sha256=digest(ROOT / 'configs/archived/experiment.lock.json'),
            source_hashes=candidate['source_hashes'], training_started=False))
    print(f'Prepared: {RUN_ROOT}. No model, preflight or training started.')

def require_prepared():
    from .data import native
    from fpn_experiment.runtime import configure
    configure('cpu', 42)
    if not lock_path().exists():
        raise FileNotFoundError('First run: python run.py prepare')
    _, _, manifest = native.verify_prepared()
    cfg = make_config('head_only', manifest)
    expected = dict(config={k: v for k, v in cfg.items() if k not in ('mode', 'seed')},
                    source_hashes=full_hashes(manifest))
    if read(lock_path()) != expected:
        raise ValueError('New-run source, config, data or environment differs; resume is blocked')

def engine():
    if RUN_KIND != 'new':
        raise ValueError('Archived training is preserved; use a new run')
    require_prepared()
    from . import training
    return training

def preflight_is_current():
    path = RUN_ROOT / 'checks/preflight.json'
    return path.exists() and read(path).get('status') == 'passed' and read(path).get('source_hashes') == protocol_hashes()
