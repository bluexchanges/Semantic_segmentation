"""One paired pilot; native resolution, original backbone/head and optimizer."""
import copy
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import time

from expanded_data import ROOT, BASE, VOC, WEIGHTS, loader, protocol_hashes, verify_prepared
import torch
from fpn_experiment.config import baseline_config
from fpn_experiment.io import json_read, json_write, sha256
from fpn_experiment.runtime import configure, environment, synchronize
from fpn_experiment.model import build_model
from fpn_experiment.training import build_optimizer, build_scheduler, train_epoch
from fpn_experiment.metrics import SegmentationMetrics, cross_entropy_sum
from fpn_experiment.stopping import EarlyStopping
from fpn_experiment.checkpoint import save_checkpoint, load_checkpoint, read_checkpoint


def now():
    return datetime.now(timezone.utc).isoformat()


@torch.no_grad()
def evaluate_native(model,batches,*,device="cpu",progress=False,description="Native evaluation"):
    model.eval()
    meter=SegmentationMetrics()
    loss_sum,pixels=0.0,0
    if progress:
        from tqdm import tqdm
        batches=tqdm(batches,desc=description,unit="batch",leave=False)
    for batch in batches:
        logits=model(batch["images"].to(device))
        for low,target,(h,w) in zip(logits,batch["native_targets"],batch["sizes"]):
            # Crop padding before argmax/loss. Never rescale padded canvas onto GT.
            native=low[:,:h,:w]
            if tuple(native.shape[-2:]) != tuple(target.shape):
                raise ValueError("Unpadding/native mask shape mismatch")
            target=target.to(device)
            if not torch.isfinite(native).all().item():
                raise FloatingPointError("Nonfinite native evaluation logits")
            loss,count=cross_entropy_sum(native,target)
            loss_sum+=float(loss.item())
            pixels+=count
            meter.update(native.argmax(0),target)
    result=meter.compute()
    return {**result,"loss":loss_sum/pixels if pixels else None,"valid_pixels":pixels}


def _timed(action):
    start=time.perf_counter()
    value=action()
    return value,time.perf_counter()-start


def _copy_atomic(source,target):
    target=Path(target)
    temp=target.with_name(target.name+".tmp")
    try:
        shutil.copyfile(source,temp)
        os.replace(temp,target)
    finally:
        temp.unlink(missing_ok=True)


def make_config(mode,manifest):
    cfg=baseline_config(mode,42)
    cfg.update(image_size="native", geometry="original pixels; right/bottom pad to batch max multiple of 32",
               augmentation="horizontal flip 0.5 only; no resize, random scale or crop",
               train_count=manifest["actual_train_count"],max_epochs=50,
               batch_policy="aspect-ratio buckets; complete epoch; max batch 8; remainder retained",
               protocol="expanded_native_pilot_v1",device="cpu",environment=environment("cpu"))
    return cfg


def _freeze(cfg,hashes):
    common={k:v for k,v in cfg.items() if k not in ("mode","seed")}
    value=dict(config=common,source_hashes=hashes)
    path=ROOT/"experiment.lock.json"
    if path.exists():
        if json_read(path)!=value:
            raise ValueError("Expanded source/config/environment changed after lock")
    else:
        json_write(path,value)


def preflight():
    splits,rows,manifest=verify_prepared()
    configure("cpu",42)
    report=dict(status="running",checked_at=now(),source_hashes=protocol_hashes(),modes={})
    generator=torch.Generator().manual_seed(42)
    # Use large real input sizes; discard updated parameters after the check.
    by_id={r["image_id"]:r for r in rows}
    ids=sorted(splits["train"],key=lambda i:by_id[i]["width"]*by_id[i]["height"],reverse=True)[:8]
    for mode in ("head_only","full_finetune"):
        model=build_model(mode=mode,seed=42,weights_path=WEIGHTS)
        cfg=make_config(mode,manifest)
        optimizer=build_optimizer(model,cfg)
        batch=next(iter(loader(ids,rows,generator)))
        result,seconds=_timed(lambda:train_epoch(model,[batch],optimizer=optimizer,
                                               device="cpu",progress=True,description=f"Preflight {mode}"))
        report["modes"][mode]=dict(shape=list(batch["images"].shape),seconds=seconds,loss=result["loss"])
        print(f"Preflight {mode}: {batch['images'].shape}, {seconds:.2f}s",flush=True)
        del model,optimizer,batch
    report["status"]="passed"
    json_write(ROOT/"checks/preflight.json",report)
    return report


def fit(mode,*,resume=False):
    configure("cpu",42)
    splits,rows,manifest=verify_prepared()
    cfg=make_config(mode,manifest)
    hashes={**protocol_hashes(),"data":manifest["selected_data_sha256"],
            **{n:manifest["split_hashes"][n] for n in ("train","val","test")}}
    check=json_read(ROOT/"checks/preflight.json")
    if check["status"]!="passed" or check["source_hashes"]!=protocol_hashes():
        raise ValueError("Preflight must pass on the current code")
    _freeze(cfg,hashes)
    folder=ROOT/"runs/seed_42"/mode
    existing=json_read(folder/"status.json") if (folder/"status.json").exists() else {}
    if existing.get("status")=="completed":
        print(f"{mode} already completed.",flush=True)
        return existing
    if resume and existing.get("status")=="failed":
        raise ValueError("Do not resume a failed numerical baseline")
    if folder.exists() and not resume:
        status=json_read(folder/"status.json") if (folder/"status.json").exists() else {}
        if status.get("status")=="completed":
            print(f"{mode} already completed.",flush=True)
            return status
        raise FileExistsError(f"{folder} exists; use --resume if interrupted")
    folder.mkdir(parents=True,exist_ok=resume)
    lock=folder/"process.lock"
    with lock.open("x",encoding="utf-8") as stream:
        json.dump(dict(pid=os.getpid(),started_at=now()),stream)
    status=dict(status="initializing",mode=mode,seed=42,epoch=0)
    started=time.perf_counter()
    try:
        model=build_model(mode=mode,seed=42,weights_path=WEIGHTS)
        optimizer=build_optimizer(model,cfg)
        scheduler=build_scheduler(optimizer,cfg)
        stopper=EarlyStopping(cfg["patience"],cfg["min_delta"])
        generator=torch.Generator().manual_seed(42)
        history=[]
        epoch=0
        prior_seconds=0.0
        if resume:
            old=json_read(folder/"status.json")
            if old["status"]=="failed":
                raise ValueError("Do not resume a failed numerical baseline")
            prior_seconds=old.get("elapsed_seconds",0.0)
            epoch=load_checkpoint(folder/"last.pt",model=model,optimizer=optimizer,scheduler=scheduler,
                                  stopper=stopper,expected_config=cfg,expected_source_hashes=hashes,
                                  data_generator=generator)
            payload=read_checkpoint(folder/"last.pt")
            history=payload.get("history",[])
            best_epoch=stopper.state_dict()["best_epoch"]
            if best_epoch is not None:
                actual=read_checkpoint(folder/"best.pt")["epoch"] if (folder/"best.pt").exists() else None
                if actual!=best_epoch:
                    if best_epoch==epoch: _copy_atomic(folder/"last.pt",folder/"best.pt")
                    else: raise ValueError("Best checkpoint inconsistent with resume state")
        else:
            save_checkpoint(folder/"last.pt",model=model,optimizer=optimizer,scheduler=scheduler,
                            stopper=stopper,epoch=0,config=cfg,source_hashes=hashes,
                            data_generator=generator,history=[])
        json_write(folder/"config.json",cfg)
        json_write(folder/"history.json",history)
        status.update(status="running",epoch=epoch,started_at=now(),
                      best_epoch=stopper.state_dict()["best_epoch"],best_val_miou=stopper.state_dict()["best_miou"],
                      trainable_params=sum(p.numel() for p in model.parameters() if p.requires_grad))
        json_write(folder/"status.json",status)
        print(f"\nPILOT {mode}, 700 real photos/native pixels, seed 42; max {cfg['max_epochs']} epochs",flush=True)
        train_eval=loader(splits["train"],rows,generator)
        validation=loader(splits["val"],rows,generator)
        stop=stopper.state_dict()["bad_epochs"]>=cfg["patience"]
        for current in range(epoch+1,cfg["max_epochs"]+1):
            if stop: break
            status.update(attempted_epoch=current,phase="train")
            json_write(folder/"status.json",status)
            rates=[g["lr"] for g in optimizer.param_groups]
            batches=loader(splits["train"],rows,generator,training=True,seed=42,epoch=current)
            train,seconds=_timed(lambda:train_epoch(model,batches,optimizer=optimizer,device="cpu",
                                                  progress=True,description=f"{mode} epoch {current}"))
            status["phase"]="train_eval"
            train_metrics,train_eval_seconds=_timed(lambda:evaluate_native(
                model,train_eval,progress=True,description="Native train-eval"))
            status["phase"]="validation"
            val,val_seconds=_timed(lambda:evaluate_native(model,validation,progress=True,
                                                         description="Native validation"))
            if not train_metrics["valid"] or not val["valid"]:
                raise ValueError("Seven-class metric invalid")
            decision=stopper.update(epoch=current,val_miou=val["miou"])
            scheduler.step()
            row=dict(epoch=current,train_aug_loss=train["loss"],train_eval_loss=train_metrics["loss"],
                     val_loss=val["loss"],train_eval_miou=train_metrics["miou"],val_miou=val["miou"],
                     train_val_gap=train_metrics["miou"]-val["miou"],val_iou=val["iou"],
                     learning_rates=rates,train_seconds=seconds,train_eval_seconds=train_eval_seconds,
                     val_seconds=val_seconds)
            history.append(row)
            status["phase"]="checkpoint"
            save_checkpoint(folder/"last.pt",model=model,optimizer=optimizer,scheduler=scheduler,stopper=stopper,
                            epoch=current,config=cfg,source_hashes=hashes,data_generator=generator,history=history)
            if decision["save_best"]: _copy_atomic(folder/"last.pt",folder/"best.pt")
            json_write(folder/"history.json",history)
            epoch,stop=current,decision["should_stop"]
            status.update(epoch=epoch,phase="epoch_complete",best_epoch=stopper.state_dict()["best_epoch"],
                          best_val_miou=stopper.state_dict()["best_miou"],
                          elapsed_seconds=prior_seconds+time.perf_counter()-started,updated_at=now())
            json_write(folder/"status.json",status)
            print(f"Epoch {current:02d} | train={train_metrics['miou']:.4f} val={val['miou']:.4f} "
                  f"best={status['best_val_miou']:.4f} patience={stopper.state_dict()['bad_epochs']}/10 "
                  f"| train {seconds:.1f}s eval {train_eval_seconds+val_seconds:.1f}s",flush=True)
        status.update(status="completed",stop_reason="early_stopping" if stop else "max_epochs",finished_at=now())
        print(f"COMPLETED {mode}: best val={status['best_val_miou']:.4f}, epoch {status['best_epoch']}",flush=True)
        return status
    except KeyboardInterrupt:
        status.update(status="interrupted",error="KeyboardInterrupt")
        raise
    except (OSError,torch.cuda.OutOfMemoryError) as error:
        status.update(status="interrupted",error=f"{type(error).__name__}: {error}")
        raise
    except BaseException as error:
        status.update(status="failed",failed_epoch=status.get("attempted_epoch"),
                      error=f"{type(error).__name__}: {error}")
        raise
    finally:
        status["elapsed_seconds"]=locals().get("prior_seconds",0)+time.perf_counter()-started
        json_write(folder/"status.json",status)
        lock.unlink(missing_ok=True)
