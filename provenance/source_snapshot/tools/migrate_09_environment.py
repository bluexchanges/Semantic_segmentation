"""Stage experiment 09 for a fresh run in this environment; never train/resume.

The original code and source hashes stay identical. Only the environment entry in
the NEW experiment lock changes. Old checkpoints are deliberately not copied.
"""
import argparse
import copy
from datetime import datetime, timezone
import hashlib
import importlib
import json
from pathlib import Path
import shutil
import sys
import urllib.request

REPO = Path(__file__).resolve().parents[1]
SOURCE = REPO / "09_semantic_fpn_coco"
DESTINATION = REPO / "09_semantic_fpn_coco_local"


def digest(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_once_json(path, value):
    """Idempotent creation; an existing different lock is never replaced."""
    path = Path(path)
    if path.exists():
        if read_json(path) != value:
            raise ValueError(f"Existing metadata differs; kept unchanged: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def copy_once(source, destination):
    source, destination = Path(source), Path(destination)
    if destination.exists():
        if digest(source) != digest(destination):
            raise ValueError(f"Existing snapshot differs; kept unchanged: {destination}")
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive creation prevents overwriting another run's files.
    with source.open("rb") as incoming, destination.open("xb") as outgoing:
        shutil.copyfileobj(incoming, outgoing)


def environment_only_lock(original, candidate_config):
    candidate = {k: v for k, v in candidate_config.items() if k not in ("mode", "seed")}
    before = {k: v for k, v in original["config"].items() if k != "environment"}
    after = {k: v for k, v in candidate.items() if k != "environment"}
    if before != after:
        changed = sorted(k for k in before.keys() | after.keys() if before.get(k) != after.get(k))
        raise ValueError(f"Migration permits only environment changes; changed: {changed}")
    result = copy.deepcopy(original)
    result["config"] = candidate
    return result


def asset_path(root, relative):
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError("Asset path leaves the snapshot")
    return path


def verify_present_assets(root, manifest):
    missing = []
    for item in [manifest["checkpoint"], *manifest["official_sources"]]:
        path = asset_path(root, item["path"])
        if not path.exists():
            missing.append(item)
        elif digest(path) != item["sha256"]:
            raise ValueError(f"Asset checksum mismatch; kept unchanged: {path}")
    return missing


def stage_snapshot():
    original = read_json(SOURCE / "experiment.lock.json")
    manifest_path = SOURCE / "assets/manifest.json"
    if digest(manifest_path) != original["source_hashes"]["official_assets"]:
        raise ValueError("Original official manifest differs from the frozen 09 lock")
    manifest = read_json(manifest_path)
    if manifest["checkpoint"]["sha256"] != original["source_hashes"]["pretrained"]:
        raise ValueError("COCO checkpoint identity differs from frozen 09")
    code = sorted(SOURCE.glob("*.py"))
    code_hash = hashlib.sha256(b"".join(p.name.encode() + p.read_bytes() for p in code)).hexdigest()
    if code_hash != original["source_hashes"]["semantic_code"]:
        raise ValueError("Original experiment 09 source changed after lock")
    for path in [*code, *sorted((SOURCE / "checks").glob("test*.py")), manifest_path]:
        copy_once(path, DESTINATION / path.relative_to(SOURCE))
    for item in [manifest["checkpoint"], *manifest["official_sources"]]:
        source = asset_path(SOURCE / "assets", item["path"])
        if source.exists():
            if digest(source) != item["sha256"]:
                raise ValueError(f"Original asset checksum mismatch: {source}")
            copy_once(source, asset_path(DESTINATION / "assets", item["path"]))
    copy_once(SOURCE / "experiment.lock.json", DESTINATION / "provenance/original.experiment.lock.json")
    return original, manifest


def prepare():
    original, manifest = stage_snapshot()
    sys.path.insert(0, str(DESTINATION))
    experiment = importlib.import_module("semantic_experiment")
    if Path(experiment.__file__).resolve().parent != DESTINATION.resolve():
        raise ValueError("Migration must run in a fresh Python process")
    from semantic_data import native
    from fpn_experiment.runtime import configure
    import torch
    torch.set_num_threads(original["config"]["environment"]["torch_threads"])
    configure("cpu", 42)
    _, _, data_manifest = native.verify_prepared()  # Hash files only; no forward/backward.
    base = experiment.color_experiment.protocol_hashes()
    parent_lock = read_json(REPO / "08_fpn_colorjitter/experiment.lock.json")
    if any(parent_lock["source_hashes"].get(k) != v for k, v in base.items()):
        raise ValueError("Frozen 08 dependency differs")
    hashes = dict(base)
    hashes["baseline_pretrained"] = hashes["pretrained"]
    hashes["pretrained"] = manifest["checkpoint"]["sha256"]
    hashes.update(official_assets=digest(DESTINATION / "assets/manifest.json"),
                  semantic_code=hashlib.sha256(b"".join(
                      p.name.encode() + p.read_bytes() for p in sorted(DESTINATION.glob("*.py")))).hexdigest(),
                  data=data_manifest["selected_data_sha256"], **data_manifest["split_hashes"])
    if hashes != original["source_hashes"]:
        raise ValueError("Source/data/splits/pretrained identities differ from frozen 09")
    cfg = experiment.make_config("head_only", data_manifest)
    lock = environment_only_lock(original, cfg)
    # Both modes may later share this new lock; no model is initialized here.
    if environment_only_lock(original, experiment.make_config("full_finetune", data_manifest)) != lock:
        raise ValueError("A/B common configuration differs")
    write_once_json(DESTINATION / "experiment.lock.json", lock)
    record_path = DESTINATION / "provenance/migration.json"
    prior = read_json(record_path) if record_path.exists() else {}
    before, after = original["config"]["environment"], cfg["environment"]
    record = dict(schema=1, kind="fresh-run environment migration; no checkpoint resume",
        created_at=prior.get("created_at", datetime.now(timezone.utc).isoformat()),
        source_root=str(SOURCE), destination_root=str(DESTINATION),
        original_lock_sha256=digest(SOURCE / "experiment.lock.json"),
        new_lock_sha256=digest(DESTINATION / "experiment.lock.json"),
        source_hashes_unchanged=True, changed_config_fields=["environment"],
        environment_changes={k: {"old": before.get(k), "new": after.get(k)}
                             for k in before.keys() | after.keys() if before.get(k) != after.get(k)},
        checkpoints_copied=False, training_started=False)
    write_once_json(record_path, record)
    missing = verify_present_assets(DESTINATION / "assets", manifest)
    print(f"Environment prepared: {DESTINATION}")
    print("Verified frozen source, data and splits. Original lock preserved. No model/preflight/training started.")
    if missing:
        print("Assets still required: " + ", ".join(item["path"] for item in missing))
    else:
        experiment.protocol_hashes()  # Include actual COCO checksum/MD5 validation.
        print("All pinned official assets verified.")
    return manifest


def fetch_asset(item, destination):
    """Download pinned bytes to a temporary file; verify BEFORE publishing."""
    if not item["url"].startswith("https://"):
        raise ValueError("Expected a pinned HTTPS asset URL")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temp = destination.with_name(destination.name + ".part")
    request = urllib.request.Request(item["url"], headers={"User-Agent": "SemanticFPN-environment-migration"})
    with urllib.request.urlopen(request, timeout=60) as response, temp.open("wb") as output:
        shutil.copyfileobj(response, output, length=1024 * 1024)
    if digest(temp) != item["sha256"]:
        raise ValueError(f"Downloaded asset checksum mismatch: {temp}")
    if "bytes" in item and temp.stat().st_size != item["bytes"]:
        raise ValueError("Downloaded asset size mismatch")
    # Do not overwrite a destination published by another process.
    with temp.open("rb") as incoming, destination.open("xb") as outgoing:
        shutil.copyfileobj(incoming, outgoing, length=1024 * 1024)
    temp.unlink()
    print(f"Verified and restored: {destination.name}", flush=True)


def restore_assets():
    manifest = prepare()
    for item in verify_present_assets(DESTINATION / "assets", manifest):
        fetch_asset(item, asset_path(DESTINATION / "assets", item["path"]))
    import semantic_experiment
    semantic_experiment.protocol_hashes()
    print("All official assets verified against the original frozen manifest. No training started.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "assets"))
    args = parser.parse_args(argv)
    if args.command == "prepare":
        prepare()
    else:
        restore_assets()


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    try:
        main()
    except Exception as error:
        print(f"{type(error).__name__}: {error}", file=sys.stderr)
        raise SystemExit(1)
