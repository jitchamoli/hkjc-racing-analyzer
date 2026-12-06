"""Serialize production artifact readers with model/calibrator publication."""
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import threading

import config

_lock_state = threading.local()
PRODUCTION_ARTIFACTS = (
    'hkjc_racing_model.pkl', 'hkjc_racing_model.sha256',
    'blend_calibrator.pkl', 'blend_calibrator.sha256',
    'pure_calibrator.pkl', 'pure_calibrator.sha256',
)


def _transaction_dir(model_dir: Path) -> Path:
    return Path(model_dir) / '.production-artifact-transaction'


def persist_artifact_snapshot(model_dir: Path) -> None:
    """Persist the prior artifact set before a production refresh begins."""
    model_dir = Path(model_dir)
    transaction_dir = _transaction_dir(model_dir)
    transaction_dir.mkdir(mode=0o700)
    present = {}
    for name in PRODUCTION_ARTIFACTS:
        source = model_dir / name
        present[name] = source.exists()
        if present[name]:
            (transaction_dir / name).write_bytes(source.read_bytes())
    manifest_tmp = transaction_dir / 'manifest.json.tmp'
    manifest_tmp.write_text(json.dumps(present, sort_keys=True))
    os.replace(manifest_tmp, transaction_dir / 'manifest.json')


def _recover_interrupted_refresh(model_dir: Path) -> None:
    transaction_dir = _transaction_dir(model_dir)
    manifest_path = transaction_dir / 'manifest.json'
    if not manifest_path.exists():
        if transaction_dir.exists():
            for item in transaction_dir.iterdir():
                item.unlink()
            transaction_dir.rmdir()
        return
    manifest = json.loads(manifest_path.read_text())
    if set(manifest) != set(PRODUCTION_ARTIFACTS):
        raise RuntimeError('incomplete production-artifact recovery manifest')
    for name, existed in manifest.items():
        target = Path(model_dir) / name
        if existed:
            source = transaction_dir / name
            if not source.is_file():
                raise RuntimeError(f'missing transaction backup for {name}')
            temp = target.with_suffix(target.suffix + '.recovery-tmp')
            temp.write_bytes(source.read_bytes())
            os.replace(temp, target)
        else:
            target.unlink(missing_ok=True)
    for item in transaction_dir.iterdir():
        item.unlink()
    transaction_dir.rmdir()


@contextmanager
def production_artifact_lock():
    if os.environ.get('HKJC_PRODUCTION_ARTIFACT_LOCK_HELD') == '1':
        yield
        return

    depth = getattr(_lock_state, 'depth', 0)
    if depth:
        _lock_state.depth = depth + 1
        try:
            yield
        finally:
            _lock_state.depth -= 1
        return

    lock_path = Path(config.MODEL_DIR) / '.production-artifacts.lock'
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        _lock_state.depth = 1
        _recover_interrupted_refresh(lock_path.parent)
        yield
    finally:
        _lock_state.depth = 0
        fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)
