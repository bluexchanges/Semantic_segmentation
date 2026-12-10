"""Validation-first paired comparison and qualitative output, no test tuning."""
from pathlib import Path
import sys
from expanded_data import ROOT,BASE,VOC,WEIGHTS,verify_prepared,loader,protocol_hashes
import numpy as np
from PIL import Image
import torch
from fpn_experiment.io import json_read,json_write,sha256
from fpn_experiment.model import build_model
from fpn_experiment.checkpoint import read_checkpoint
from fpn_experiment.transforms import eval_transform
from fpn_experiment.metrics import restore_logits
from fpn_experiment.visuals import overlay,_plt
from expanded_train import evaluate_native


def report():
    splits,rows,manifest=verify_prepared()
    output=ROOT/"report"
    output.mkdir(parents=True,exist_ok=True)
    comparisons=[]
    histories={}
    models={}
    for mode in ("head_only","full_finetune"):
        folder=ROOT/"runs/seed_42"/mode
        status=json_read(folder/"status.json")
        if status["status"]!="completed":
            raise ValueError(f"Expanded {mode} not completed")
        history=json_read(folder/"history.json")
        histories[mode]=history
        best=next(r for r in history if r["epoch"]==status["best_epoch"])
        old_history=json_read(BASE/"runs/seed_42"/mode/"history.json")
        old_status=json_read(BASE/"runs/seed_42"/mode/"status.json")
        old_best=next(r for r in old_history if r["epoch"]==old_status["best_epoch"])
        comparisons.append(dict(mode=mode,seed=42,baseline_train_count=140,
                                expanded_train_count=manifest["actual_train_count"],
                                baseline_val_miou=old_best["val_miou"],
                                expanded_val_miou=best["val_miou"],
                                delta_val_miou=best["val_miou"]-old_best["val_miou"],
                                baseline_gap=old_best["train_val_gap"],
                                expanded_gap=best["train_val_gap"],
                                best_epoch=best["epoch"],epochs=status["epoch"],
                                elapsed_seconds=status["elapsed_seconds"],val_iou=best["val_iou"]))
        for version,directory in (("baseline",BASE/"runs/seed_42"/mode),("expanded",folder)):
            payload=read_checkpoint(directory/"best.pt")
            model=build_model(mode=mode,seed=42,weights_path=WEIGHTS)
            model.load_state_dict(payload["model"],strict=True)
            model.eval()
            models[version,mode]=model
    json_write(output/"comparison.json",dict(
        comparison=comparisons,source_hashes=protocol_hashes(),
        scope="one seed; joint effect of more data, native geometry and flip-only augmentation; validation-first",
        test_evaluated=False))
    plt=_plt()
    figure,axes=plt.subplots(2,2,figsize=(12,8))
    for row,mode in enumerate(("head_only","full_finetune")):
        for version,h,style in (("baseline",json_read(BASE/"runs/seed_42"/mode/"history.json"),"--"),
                                ("expanded",histories[mode],"-")):
            x=[r["epoch"] for r in h]
            axes[row,0].plot(x,[r["val_miou"] for r in h],style,label=version+" val")
            axes[row,0].plot(x,[r["train_eval_miou"] for r in h],style,label=version+" train",alpha=0.5)
            axes[row,1].plot(x,[r["train_val_gap"] for r in h],style,label=version)
        axes[row,0].set_title(mode+": mIoU")
        axes[row,1].set_title(mode+": train-val gap")
        for axis in axes[row]:
            axis.legend()
            axis.grid(alpha=.2)
            axis.set_xlabel("Epoch")
    figure.tight_layout()
    figure.savefig(output/"learning_curves.png",dpi=140)
    plt.close(figure)
    ids=splits["val"][:8]
    fig,axes=plt.subplots(len(ids),6,figsize=(24,3*len(ids)),squeeze=False)
    from fpn_experiment.data import remap_mask
    from expanded_data import NativeDataset,collate_native
    with torch.no_grad():
        for index,image_id in enumerate(ids):
            with Image.open(VOC/"JPEGImages"/f"{image_id}.jpg") as source:
                image=source.convert("RGB")
            with Image.open(VOC/"SegmentationClass"/f"{image_id}.png") as source:
                gt=remap_mask(np.array(source))
            old_input=eval_transform(image,Image.fromarray(gt),image_id=image_id)["image"].unsqueeze(0)
            native=collate_native([NativeDataset([image_id])[0]])["images"]
            panels=[np.asarray(image),overlay(image,gt)]
            titles=["Original","Ground truth"]
            for mode in ("head_only","full_finetune"):
                baseline=restore_logits(models["baseline",mode](old_input)[0],size=gt.shape).argmax(0).numpy().astype(np.uint8)
                expanded=models["expanded",mode](native)[0,:,:gt.shape[0],:gt.shape[1]].argmax(0).numpy().astype(np.uint8)
                panels.extend([overlay(image,baseline),overlay(image,expanded)])
                titles.extend([mode+" 140/320",mode+f" {manifest['actual_train_count']}/native"])
                dest=output/"overlays"/mode
                dest.mkdir(parents=True,exist_ok=True)
                Image.fromarray(overlay(image,expanded)).save(dest/f"{image_id}_overlay.png")
            for ax,panel,title in zip(axes[index],panels,titles):
                ax.imshow(panel)
                ax.axis("off")
                ax.set_title(title+"\n"+image_id,fontsize=8)
    fig.tight_layout()
    fig.savefig(output/"qualitative_val.png",dpi=120)
    plt.close(fig)
    text=["# Pilot 700 real photos / native geometry, seed 42","",
          "Validation-only comparison on the exact same 30 heldout IDs. The 30 internal test IDs were not used for training or model selection.",
          "The new source uses official VOC train+val; this is NOT evaluation on the independent official VOC val benchmark.","",
          "| Mode | Old val mIoU | New val mIoU | Delta (pp) | Old gap | New gap | Best epoch |",
          "| --- | --- | --- | --- | --- | --- | --- |"]
    for r in comparisons:
        text.append(f"| {r['mode']} | {r['baseline_val_miou']*100:.2f}% | {r['expanded_val_miou']*100:.2f}% | "
                    f"{r['delta_val_miou']*100:+.2f} | {r['baseline_gap']:.4f} | {r['expanded_gap']:.4f} | {r['best_epoch']} |")
    text+=["","This is one paired seed. The combined data/geometry/augmentation change does not isolate the effect of increasing data alone.",
           "No class weighting, LR tuning, BatchNorm freezing or backbone/head changes were applied.",
           "Training starts again from ImageNet pretrained weights, not from the old segmentation checkpoint.",
           "Native RGB/masks retain resolution and aspect ratio. Batch padding is removed before scoring.",
           "Augmentation: flip 0.5 only; no random crop/scale. Padded mask pixels are ignored (255).","",
           "![Curves](learning_curves.png)","","![Validation predictions](qualitative_val.png)",""]
    (output/"REPORT.md").write_text("\n".join(text),encoding="utf-8")
    print("Validation paired comparison:",flush=True)
    for row in comparisons:
        print(f"{row['mode']}: {row['baseline_val_miou']:.4f} -> {row['expanded_val_miou']:.4f}, "
              f"delta {row['delta_val_miou']*100:+.2f} pp",flush=True)
    print(f"Report: {output/'REPORT.md'}",flush=True)
    return comparisons
