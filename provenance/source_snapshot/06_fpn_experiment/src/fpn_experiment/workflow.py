"""Explicit user-invoked steps. Nothing runs at import time."""
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import time
from .config import baseline_config, validate_config
from .io import EXPERIMENT, json_read, json_write, sha256, source_hashes
from .splits import validate_splits


def stamp():
    return datetime.now(timezone.utc).isoformat()


def _text_write(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)


def _asset_hash(voc, splits):
    value = hashlib.sha256()
    for image_id in sorted(set(sum(splits.values(), []))):
        for folder, suffix in (("JPEGImages", ".jpg"), ("SegmentationClass", ".png")):
            value.update(f"{folder}/{image_id}{suffix}".encode())
            value.update(sha256(Path(voc) / folder / f"{image_id}{suffix}").encode())
    return value.hexdigest()


def verify_prepared(voc, split_dir):
    split_dir = Path(split_dir)
    manifest = json_read(split_dir / "prepared.json")
    splits = {n: (split_dir / f"{n}.txt").read_text().split()
              for n in ("train", "val", "test")}
    for name in splits:
        if sha256(split_dir / f"{name}.txt") != manifest["split_hashes"][name]:
            raise ValueError(f"Prepared split changed: {name}")
    if sha256(split_dir / "source_index.json") != manifest["source_index_sha256"]:
        raise ValueError("Prepared source index changed")
    official_path = Path(voc) / "ImageSets/Segmentation/train.txt"
    if sha256(official_path) != manifest["official_train_sha256"]:
        raise ValueError("Official train list changed")
    records = json_read(split_dir / "source_index.json")
    for row in records:
        row["pixel_counts"] = {int(k): v for k, v in row["pixel_counts"].items()}
    stats = validate_splits(splits, records, set(official_path.read_text().split()))
    if stats != manifest["stats"] or _asset_hash(voc, splits) != manifest["selected_data_sha256"]:
        raise ValueError("Prepared data or statistics changed")
    return splits, manifest


def prepare(voc, split_dir):
    from .data import read_voc_records
    from .splits import make_splits
    from .visuals import preview_data
    voc, split_dir = Path(voc), Path(split_dir)
    if (split_dir / "prepared.json").exists():
        _, manifest = verify_prepared(voc, split_dir)
        print("Existing split verified; reusing it.", flush=True)
        return manifest
    records = read_voc_records(voc, progress=True)
    splits = make_splits(records, seed=42)
    stats = validate_splits(splits, records, {r["image_id"] for r in records})
    split_dir.mkdir(parents=True, exist_ok=True)
    for name, ids in splits.items():
        _text_write(split_dir / f"{name}.txt", "\n".join(ids) + "\n")
    json_write(split_dir / "source_index.json", records)
    manifest = dict(version=1, split_seed=42, algorithm="quota_reservation_greedy_v1",
                    stats=stats, source_index_sha256=sha256(split_dir / "source_index.json"),
                    official_train_sha256=sha256(voc / "ImageSets/Segmentation/train.txt"),
                    selected_data_sha256=_asset_hash(voc, splits),
                    split_hashes={n: sha256(split_dir / f"{n}.txt") for n in splits})
    preview_data(voc, splits["train"][:8], split_dir / "preview.png")
    json_write(split_dir / "prepared.json", manifest)
    for name, item in stats.items():
        print(f"{name}: {item['size']} images; class image counts={item['image_counts']}", flush=True)
    print(f"Saved splits and preview: {split_dir.resolve()}", flush=True)
    return manifest


def preflight(device, weights, split_dir=EXPERIMENT / "splits"):
    import torch
    from .model import build_model
    from .runtime import configure, environment, synchronize
    from .training import train_epoch, build_optimizer
    device = configure(device, 42)
    info = environment(device)
    hashes = source_hashes(split_dir, weights)
    if not hashes["pretrained"].startswith("f37072fd"):
        raise ValueError("Pretrained file does not match ResNet18 ImageNet1K V1 checksum")
    for suite in ("unit", "integration"):
        report_path = EXPERIMENT / "checks/results" / f"{suite}.json"
        if not report_path.exists():
            raise ValueError(f"Run tests first: run_tests.py --suite {suite} --report {report_path}")
        report = json_read(report_path)
        if (report.get("status") != "passed" or report.get("suite") != suite
                or report.get("source_sha256") != hashes["code"]):
            raise ValueError(f"{suite} tests must pass on the current source before preflight")
    payload = dict(status="running", device=device, environment=info,
                   source_hashes=hashes, checked_at=stamp(), modes={})
    path = EXPERIMENT / "checks/preflight.json"
    try:
        for mode in ("head_only", "full_finetune"):
            print(f"Preflight {mode}: batch=8, 320x320, float32, strict deterministic.", flush=True)
            model = build_model(mode=mode, seed=42, weights_path=weights).to(device)
            cfg = baseline_config(mode, 42)
            optimizer = build_optimizer(model, cfg)
            if device.startswith("cuda"):
                torch.cuda.reset_peak_memory_stats(device)
            batch = dict(images=torch.randn(8, 3, 320, 320),
                         targets=torch.randint(0, 7, (8, 320, 320)))
            synchronize(device)
            start = time.perf_counter()
            result = train_epoch(model, [batch], optimizer=optimizer, device=device, progress=True)
            synchronize(device)
            payload["modes"][mode] = dict(seconds=time.perf_counter() - start,
                                          loss=result["loss"],
                                          peak_gpu_bytes=torch.cuda.max_memory_allocated(device)
                                          if device.startswith("cuda") else None)
            del optimizer, model, batch
            if device.startswith("cuda"):
                torch.cuda.empty_cache()
        payload["status"] = "passed"
    except BaseException as error:
        payload.update(status="blocked", error=f"{type(error).__name__}: {error}")
        json_write(path, payload)
        raise
    json_write(path, payload)
    print(f"Preflight passed. Saved {path}", flush=True)
    return payload


def _loader(dataset, generator):
    from torch.utils.data import DataLoader
    from .data import collate_train, collate_eval
    return DataLoader(dataset, batch_size=8, shuffle=False, drop_last=False,
                      num_workers=0, generator=generator,
                      collate_fn=collate_train if dataset.training else collate_eval)


def _timed(device, action):
    from .runtime import synchronize
    synchronize(device)
    start = time.perf_counter()
    result = action()
    synchronize(device)
    return result, time.perf_counter() - start


def _copy_atomic(source, destination):
    source, destination = Path(source), Path(destination)
    temp = destination.with_name(destination.name + ".tmp")
    try:
        shutil.copyfile(source, temp)
        os.replace(temp, destination)
    finally:
        temp.unlink(missing_ok=True)


@contextmanager
def _run_lock(directory):
    path = directory / "process.lock"
    try:
        stream = path.open("x", encoding="utf-8")
    except FileExistsError as exc:
        raise RuntimeError(f"Run is locked: {path}. If its process has exited, remove only this stale lock before resume.") from exc
    with stream:
        stream.write(json.dumps(dict(pid=os.getpid(), started_at=stamp())))
        stream.flush()
    try:
        yield
    finally:
        path.unlink(missing_ok=True)


def _freeze_experiment(cfg, hashes):
    common = {k: v for k, v in cfg.items() if k not in ("mode", "seed")}
    value = dict(common_config=common, source_hashes=hashes)
    path = EXPERIMENT / "experiment.lock.json"
    if path.exists():
        if json_read(path) != value:
            raise ValueError("Experiment is locked to a different config/environment/source. Do not mix runs.")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="utf-8") as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
    return value


def fit(*, mode, seed, device, voc, split_dir, weights, max_epochs=None,
        config_file=None, resume=False):
    import torch
    from .checkpoint import save_checkpoint, load_checkpoint, read_checkpoint
    from .data import VOCDataset
    from .model import build_model
    from .randomness import epoch_order
    from .runtime import configure, environment
    from .stopping import EarlyStopping
    from .training import train_epoch, evaluate, build_optimizer, build_scheduler
    device = configure(device, seed)
    cfg = baseline_config(mode, seed)
    if config_file is not None:
        overrides = json_read(config_file)
        allowed = set(cfg) - {"mode", "seed"}
        if set(overrides) - allowed:
            raise ValueError(f"Unknown/reserved config keys: {set(overrides) - allowed}")
        cfg.update(overrides)
    if max_epochs is not None:
        cfg["max_epochs"] = max_epochs
    max_epochs = cfg["max_epochs"]
    cfg.update(device=device, environment=environment(device),
               voc_root=str(Path(voc).resolve()), split_dir=str(Path(split_dir).resolve()),
               weights_path=str(Path(weights).resolve()))
    validate_config(cfg)
    splits, manifest = verify_prepared(voc, split_dir)
    hashes = source_hashes(split_dir, weights)
    hashes["data"] = manifest["selected_data_sha256"]
    check = json_read(EXPERIMENT / "checks/preflight.json")
    expected_check = source_hashes(split_dir, weights)
    if (check.get("status") != "passed" or check["device"] != device
            or check["environment"] != cfg["environment"]
            or check["source_hashes"] != expected_check):
        raise ValueError("Run preflight again on this exact device/environment/source before training")
    _freeze_experiment(cfg, hashes)
    directory = EXPERIMENT / "runs" / f"seed_{seed}" / mode
    if not resume:
        directory.mkdir(parents=True, exist_ok=False)
    elif not (directory / "last.pt").is_file():
        raise FileNotFoundError(f"No last.pt to resume in {directory}")
    with _run_lock(directory):
        status_path = directory / "status.json"
        old = json_read(status_path) if status_path.exists() else {}
        if resume and old.get("status") == "failed":
            raise ValueError("This baseline run failed; do not resume a NaN/Inf or failed run as a new result")
        if resume and old.get("status") == "completed":
            raise ValueError("Run already completed; no training needed")
        model = build_model(mode=mode, seed=seed, weights_path=weights).to(device)
        optimizer = build_optimizer(model, cfg)
        scheduler = build_scheduler(optimizer, cfg)
        stopper = EarlyStopping(cfg["patience"], cfg["min_delta"])
        generator = torch.Generator().manual_seed(seed)
        epoch, history = 0, []
        if resume:
            epoch = load_checkpoint(directory / "last.pt", model=model, optimizer=optimizer,
                                    scheduler=scheduler, stopper=stopper, expected_config=cfg,
                                    expected_source_hashes=hashes, data_generator=generator)
            payload = read_checkpoint(directory / "last.pt")
            history = payload.get("history", [])
            best_epoch = stopper.state_dict()["best_epoch"]
            if best_epoch is not None:
                best_path = directory / "best.pt"
                actual = read_checkpoint(best_path)["epoch"] if best_path.exists() else None
                if actual != best_epoch:
                    if best_epoch == epoch:
                        _copy_atomic(directory / "last.pt", best_path)
                    else:
                        raise ValueError("Best checkpoint is missing/inconsistent with last checkpoint")
        else:
            save_checkpoint(directory / "last.pt", model=model, optimizer=optimizer,
                            scheduler=scheduler, stopper=stopper, epoch=0, config=cfg,
                            source_hashes=hashes, data_generator=generator, history=[])
        json_write(directory / "config.json", cfg)
        json_write(directory / "history.json", history)
        prior_seconds = float(old.get("elapsed_seconds", 0))
        start = time.perf_counter()
        peak = int(old.get("peak_gpu_bytes") or 0)
        if device.startswith("cuda"):
            torch.cuda.reset_peak_memory_stats(device)
        status = dict(status="running", mode=mode, seed=seed, epoch=epoch,
                      started_at=old.get("started_at", stamp()),
                      trainable_params=sum(p.numel() for p in model.parameters() if p.requires_grad),
                      total_params=sum(p.numel() for p in model.parameters()), elapsed_seconds=prior_seconds,
                      best_epoch=stopper.state_dict()["best_epoch"],
                      best_val_miou=stopper.state_dict()["best_miou"],
                      peak_gpu_bytes=peak if device.startswith("cuda") else None)
        json_write(status_path, status)
        print(f"\n{mode} | seed={seed} | device={device} | epochs up to {max_epochs}", flush=True)
        print(f"Trainable parameters: {status['trainable_params']:,}; output: {directory}", flush=True)
        print(f"Resize policy: {cfg['resize_backend']}", flush=True)
        print(f"Loss policy: {cfg['loss_backend']}", flush=True)
        eval_train = _loader(VOCDataset(voc, splits["train"]), generator)
        eval_val = _loader(VOCDataset(voc, splits["val"]), generator)
        try:
            stop = stopper.state_dict()["bad_epochs"] >= cfg["patience"]
            for current in range(epoch + 1, max_epochs + 1):
                if stop:
                    break
                status.update(attempted_epoch=current, phase="train")
                json_write(status_path, status)
                used_rates = [g["lr"] for g in optimizer.param_groups]
                ids = epoch_order(splits["train"], seed=seed, epoch=current)
                train_loader = _loader(VOCDataset(voc, ids, training=True, seed=seed, epoch=current), generator)
                train, train_seconds = _timed(device, lambda: train_epoch(
                    model, train_loader, optimizer=optimizer, device=device, progress=True,
                    description=f"{mode} s{seed} epoch {current}/{max_epochs}"))
                status["phase"] = "train_eval"
                train_eval, train_eval_seconds = _timed(device, lambda: evaluate(
                    model, eval_train, device=device, progress=True, description="Train-eval"))
                status["phase"] = "validation"
                val, val_seconds = _timed(device, lambda: evaluate(
                    model, eval_val, device=device, progress=True, description="Validation"))
                if not train_eval["valid"] or not val["valid"]:
                    raise ValueError("Seven-class train/validation mIoU invalid")
                decision = stopper.update(epoch=current, val_miou=val["miou"])
                scheduler.step()
                jump = val["miou"] - history[-1]["val_miou"] if history else None
                row = dict(epoch=current, train_aug_loss=train["loss"],
                           train_eval_loss=train_eval["loss"], val_loss=val["loss"],
                           train_eval_miou=train_eval["miou"], val_miou=val["miou"],
                           train_val_gap=train_eval["miou"] - val["miou"],
                           val_jump=jump, unstable_val=jump is not None and abs(jump) > 0.05,
                           val_iou=val["iou"], learning_rates=used_rates,
                           train_seconds=train_seconds, train_eval_seconds=train_eval_seconds,
                           val_seconds=val_seconds, augmentation_fallbacks=train["fallbacks"])
                history.append(row)
                status["phase"] = "checkpoint"
                save_checkpoint(directory / "last.pt", model=model, optimizer=optimizer,
                                scheduler=scheduler, stopper=stopper, epoch=current, config=cfg,
                                source_hashes=hashes, data_generator=generator, history=history)
                if decision["save_best"]:
                    _copy_atomic(directory / "last.pt", directory / "best.pt")
                json_write(directory / "history.json", history)
                epoch, stop = current, decision["should_stop"]
                if device.startswith("cuda"):
                    peak = max(peak, torch.cuda.max_memory_allocated(device))
                status.update(epoch=epoch, best_epoch=stopper.state_dict()["best_epoch"],
                              phase="epoch_complete",
                              best_val_miou=stopper.state_dict()["best_miou"],
                              peak_gpu_bytes=peak if device.startswith("cuda") else None,
                              elapsed_seconds=prior_seconds + time.perf_counter() - start,
                              updated_at=stamp())
                json_write(status_path, status)
                print(f"Epoch {current:02d} | loss={train['loss']:.4f} | "
                      f"train mIoU={train_eval['miou']:.4f} | val mIoU={val['miou']:.4f} | "
                      f"best={status['best_val_miou']:.4f} | "
                      f"patience={stopper.state_dict()['bad_epochs']}/{cfg['patience']} | "
                      f"train={train_seconds:.1f}s eval={train_eval_seconds + val_seconds:.1f}s", flush=True)
                if row["unstable_val"]:
                    print(f"Validation changed {jump * 100:+.2f} percentage points; baseline unchanged.", flush=True)
            status.update(status="completed", stop_reason="early_stopping" if stop else "max_epochs",
                          finished_at=stamp())
            print(f"Completed: {status['stop_reason']}; best checkpoint: {directory / 'best.pt'}", flush=True)
        except KeyboardInterrupt:
            status.update(status="interrupted", interrupted_at=stamp(),
                          message="Resume from last completed epoch using --resume")
            print("\nInterrupted. Last completed epoch is saved; use --resume.", flush=True)
            raise
        except (OSError, torch.cuda.OutOfMemoryError) as error:
            status.update(status="interrupted", interrupted_at=stamp(),
                          error=f"{type(error).__name__}: {error}",
                          message="Technical interruption; resolve the cause and resume unchanged config")
            raise
        except BaseException as error:
            status.update(status="failed", failed_at=stamp(),
                          failed_epoch=status.get("attempted_epoch"),
                          error=f"{type(error).__name__}: {error}")
            raise
        finally:
            status["elapsed_seconds"] = prior_seconds + time.perf_counter() - start
            json_write(status_path, status)
    return status
