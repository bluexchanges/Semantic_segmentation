import csv
from pathlib import Path
from .config import MODES, SEEDS
from .io import EXPERIMENT, json_read, json_write, sha256, source_hashes
from .reporting import summarize
from .workflow import verify_prepared, _loader, stamp


def _locked_inputs(voc, split_dir, weights, device):
    from .runtime import configure, environment
    device = configure(device, 42)
    lock = json_read(EXPERIMENT / "experiment.lock.json")
    splits, manifest = verify_prepared(voc, split_dir)
    hashes = source_hashes(split_dir, weights)
    hashes["data"] = manifest["selected_data_sha256"]
    if hashes != lock["source_hashes"]:
        raise ValueError("Data/source differs from locked experiment")
    if device != lock["common_config"]["device"] or environment(device) != lock["common_config"]["environment"]:
        raise ValueError("Use the same device/environment as the baseline")
    return device, lock, splits, hashes


def evaluate_runs(*, voc, split_dir, weights, device):
    import torch
    from .checkpoint import read_checkpoint
    from .data import VOCDataset
    from .model import build_model
    from .training import evaluate
    device, lock, splits, hashes = _locked_inputs(voc, split_dir, weights, device)
    paths = {(mode, seed): EXPERIMENT / "runs" / f"seed_{seed}" / mode
             for seed in SEEDS for mode in MODES}
    statuses = {}
    for pair, directory in paths.items():
        path = directory / "status.json"
        if not path.exists():
            raise ValueError(f"Run not started: {pair}. Finish all six attempts before test.")
        state = json_read(path)
        if state["status"] not in ("completed", "failed"):
            raise ValueError(f"Run not terminal: {pair} ({state['status']}). Do not evaluate test yet.")
        statuses[pair] = state
    destination = EXPERIMENT / "results/test_results.json"
    if destination.exists():
        cached = json_read(destination)
        if cached["source_hashes"] != hashes:
            raise ValueError("Existing test results have different source hashes")
        expected = {f"{mode}:{seed}": sha256(directory / "best.pt")
                    for (mode, seed), directory in paths.items()
                    if statuses[mode, seed]["status"] == "completed"}
        if cached.get("checkpoint_hashes") != expected:
            raise ValueError("Checkpoint changed after test evaluation")
        print(f"Verified cached test results: {destination}", flush=True)
        return cached
    generator = torch.Generator().manual_seed(42)
    loader = _loader(VOCDataset(voc, splits["test"]), generator)
    rows, checkpoint_hashes = [], {}
    for (mode, seed), directory in paths.items():
        state = statuses[mode, seed]
        row = dict(mode=mode, seed=seed, status=state["status"], test_miou=None)
        if state["status"] == "completed":
            cfg = json_read(directory / "config.json")
            if cfg["mode"] != mode or cfg["seed"] != seed:
                raise ValueError(f"Run mode/seed differs from directory: {directory}")
            common = {k: v for k, v in cfg.items() if k not in ("mode", "seed")}
            if common != lock["common_config"]:
                raise ValueError(f"Run config differs from lock: {directory}")
            payload = read_checkpoint(directory / "best.pt")
            if payload["source_hashes"] != hashes or payload["config"] != cfg:
                raise ValueError(f"Checkpoint provenance differs: {directory}")
            model = build_model(mode=mode, seed=seed, weights_path=weights).to(device)
            model.load_state_dict(payload["model"], strict=True)
            metrics = evaluate(model, loader, device=device, progress=True,
                               description=f"Test {mode} seed {seed}")
            if not metrics["valid"]:
                raise ValueError(f"Invalid seven-class test metric: {directory}")
            row.update(test_miou=metrics["miou"], iou=metrics["iou"],
                       pixel_accuracy=metrics["pixel_accuracy"], test_loss=metrics["loss"],
                       best_epoch=payload["epoch"], epochs=state["epoch"],
                       stop_reason=state["stop_reason"],
                       best_val_miou=payload["stopper"]["best_miou"],
                       trainable_params=state["trainable_params"],
                       elapsed_seconds=state["elapsed_seconds"],
                       peak_gpu_bytes=state.get("peak_gpu_bytes"))
            checkpoint_hashes[f"{mode}:{seed}"] = sha256(directory / "best.pt")
            print(f"{mode} seed {seed}: test mIoU={metrics['miou']:.4f}", flush=True)
            del model
            if device.startswith("cuda"):
                torch.cuda.empty_cache()
        else:
            row["error"] = state.get("error", "Run failed")
            row["failed_epoch"] = state.get("failed_epoch")
            row["failed_phase"] = state.get("phase")
        rows.append(row)
    result = dict(created_at=stamp(), source_hashes=hashes,
                  checkpoint_hashes=checkpoint_hashes, rows=rows, summary=summarize(rows))
    json_write(destination, result)
    return result


def render_report(*, voc, split_dir, weights, device):
    from .checkpoint import read_checkpoint
    from .model import build_model
    from .visuals import NAMES, plot_histories, qualitative
    device, lock, splits, hashes = _locked_inputs(voc, split_dir, weights, device)
    result = json_read(EXPERIMENT / "results/test_results.json")
    if result["source_hashes"] != hashes:
        raise ValueError("Test results differ from locked source")
    for row in result["rows"]:
        if row["status"] == "completed":
            path = EXPERIMENT / "runs" / f"seed_{row['seed']}" / row["mode"] / "best.pt"
            if sha256(path) != result["checkpoint_hashes"][f"{row['mode']}:{row['seed']}"]:
                raise ValueError("Best checkpoint changed after test evaluation")
    output = EXPERIMENT / "report"
    output.mkdir(parents=True, exist_ok=True)
    histories = {}
    for seed in SEEDS:
        for mode in MODES:
            path = EXPERIMENT / "runs" / f"seed_{seed}" / mode / "history.json"
            histories[mode, seed] = json_read(path) if path.exists() else []
    plot_histories(histories, output / "curves.png")
    columns = ["mode", "seed", "status", "test_miou", "pixel_accuracy", "best_epoch",
               "epochs", "stop_reason", "trainable_params", "elapsed_seconds", "peak_gpu_bytes"] + NAMES
    with (output / "results.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for row in result["rows"]:
            data = {key: row.get(key) for key in columns}
            data.update(dict(zip(NAMES, row.get("iou", []))))
            writer.writerow(data)
    lines = ["# Báo cáo ResNet18 + FPN", "",
             "So sánh head-only và full fine-tune trên cùng 140/30/30 ảnh; "
             "3 seed chỉ thay đổi quá trình huấn luyện, không đổi split.", "",
             "## Kết quả test", "",
             "| Mode | Seed | Trạng thái | mIoU | Pixel accuracy | Best epoch | Epoch dừng |",
             "| --- | --- | --- | --- | --- | --- | --- |"]
    for row in result["rows"]:
        def number(value):
            return f"{value:.4f}" if value is not None else "N/A"
        lines.append(f"| {row['mode']} | {row['seed']} | {row['status']} | "
                     f"{number(row.get('test_miou'))} | {number(row.get('pixel_accuracy'))} | "
                     f"{row.get('best_epoch', 'N/A')} | {row.get('epochs', 'N/A')} |")
    lines += ["", "## Tổng hợp và chênh lệch theo seed", ""]
    for mode, values in result["summary"]["modes"].items():
        lines.append(f"- {mode}: n={values['n']}, mean={number(values['mean'])}, "
                     f"SD mẫu={number(values['std'])}.")
    paired = result["summary"]["paired"]
    lines.append(f"- B−A theo seed: {paired['deltas']}; mean={number(paired['mean'])}, "
                 f"SD mẫu={number(paired['std'])}.")
    lines += ["", "## IoU từng lớp", "",
              "| Mode | Seed | " + " | ".join(NAMES) + " |",
              "| --- | --- | " + " | ".join(["---"] * 7) + " |"]
    for row in result["rows"]:
        values = row.get("iou", [None] * 7)
        lines.append(f"| {row['mode']} | {row['seed']} | " + " | ".join(number(v) for v in values) + " |")
    stats = json_read(Path(split_dir) / "prepared.json")["stats"]
    lines += ["", "## Thống kê dữ liệu", "",
              "| Lớp | Ảnh train | Ảnh val | Ảnh test | Pixel train | Pixel val | Pixel test |",
              "| --- | --- | --- | --- | --- | --- | --- |"]
    for i, name in enumerate(NAMES):
        counts = [stats[n]["image_counts"][i] for n in ("train", "val", "test")]
        pixels = [stats[n]["pixel_counts"][i] for n in ("train", "val", "test")]
        lines.append(f"| {name} | " + " | ".join(str(v) for v in counts + pixels) + " |")
    lines += ["", "## Dừng huấn luyện, overfit và hướng xử lý đề xuất", ""]
    for row in result["rows"]:
        mode, seed = row["mode"], row["seed"]
        if row["status"] != "completed":
            lines.append(f"- {mode}, seed {seed}: thất bại ở epoch {row.get('failed_epoch')}, "
                         f"pha {row.get('failed_phase')} — {row.get('error')}. "
                         "Giữ trạng thái thất bại; cần chẩn đoán nguyên nhân trong thí nghiệm riêng.")
            continue
        history = histories[mode, seed]
        best = next(r for r in history if r["epoch"] == row["best_epoch"])
        mean_train_seconds = sum(r["train_seconds"] for r in history) / len(history)
        lines.append(f"- {mode}, seed {seed}: dừng ở epoch {row['epochs']} do {row['stop_reason']}; "
                     f"best epoch {row['best_epoch']}; train−val mIoU={best['train_val_gap']:.4f}; "
                     f"val−train_eval loss={best['val_loss'] - best['train_eval_loss']:.4f}; "
                     f"train trung bình {mean_train_seconds:.2f}s/epoch; "
                     f"tổng thời gian gồm đánh giá/checkpoint {row['elapsed_seconds']:.1f}s.")
        weak = [NAMES[i] for i, value in enumerate(row["iou"]) if i > 0 and value < 0.05]
        if weak:
            lines.append(f"  IoU dưới 0.05 ở {', '.join(weak)}: đề xuất xem diện tích/số mẫu, "
                         "ảnh nhầm lớp và mất cân bằng pixel; class weight chỉ là thí nghiệm phụ chưa chạy.")
        unstable = [r["epoch"] for r in history if r.get("unstable_val")]
        if unstable:
            lines.append(f"  Validation dao động trên 5 điểm phần trăm ở epoch {unstable}; "
                         "cấu hình được giữ nguyên. Đề xuất kiểm tra thống kê BatchNorm và đường cong tối ưu "
                         "trong thí nghiệm chẩn đoán riêng, không thay kết quả baseline.")
        if best["train_val_gap"] > 0.15:
            lines.append("  Gap trên 0.15 là dấu hiệu cần kiểm tra overfit; đề xuất đánh giá thêm dữ liệu "
                         "hoặc regularization ở thí nghiệm sau, không sửa baseline này.")
        elif row["stop_reason"] == "early_stopping":
            lines.append("  Đã hết patience theo validation: đề xuất kiểm tra lớp ngừng cải thiện, "
                         "chất lượng nhãn và đường cong tối ưu trước khi cân nhắc ngân sách/LR ở lượt nghiên cứu sau.")
        else:
            lines.append("  Đã đạt giới hạn epoch: nếu validation còn tăng, đề xuất ngân sách chung lớn hơn "
                         "cho cả hai mode trong thí nghiệm riêng.")
    valid_seeds = sorted(int(s) for s in paired["deltas"])
    lines += ["", "## Ảnh định tính", ""]
    if valid_seeds:
        seed = valid_seeds[0]
        models = {}
        for mode in MODES:
            path = EXPERIMENT / "runs" / f"seed_{seed}" / mode / "best.pt"
            model = build_model(mode=mode, seed=seed, weights_path=weights).to(device)
            model.load_state_dict(read_checkpoint(path)["model"], strict=True)
            model.eval()
            models[mode] = model
        selection = qualitative(voc, splits["test"], models=models, device=device,
                                seed=seed, destination=output / "qualitative.png")
        json_write(output / "qualitative_selection.json", selection)
        lines += [f"Dùng seed nhỏ nhất có đủ cặp hợp lệ: {seed}. Chọn 4 ảnh có điểm thấp nhất "
                  "và 4 ảnh cao nhất theo trung bình A/B của IoU foreground từng ảnh "
                  "(chỉ các lớp có union > 0), dùng cùng ID cho hai mode. "
                  "Lựa chọn minh họa sau đánh giá không ảnh hưởng checkpoint hoặc metric toàn test.",
                  "", "![So sánh định tính](qualitative.png)"]
    else:
        lines.append("Chưa có cặp seed hợp lệ để tạo lưới so sánh A/B; thí nghiệm chưa hoàn tất.")
    lines += ["", "## Kết luận và giới hạn", ""]
    if not result["summary"]["complete"]:
        lines.append("Thiếu lượt hợp lệ; chưa có kết quả đầy đủ của 6 lượt baseline.")
    elif all(d > 0 for d in paired["deltas"].values()):
        lines.append("Mode B có test mIoU cao hơn A ở cả 3 seed trong cấu hình và split này.")
    elif all(d < 0 for d in paired["deltas"].values()):
        lines.append("Mode A có test mIoU cao hơn B ở cả 3 seed trong cấu hình và split này.")
    else:
        lines.append("Chênh lệch giữa hai mode không nhất quán về dấu qua các seed; chưa thấy ưu thế nhất quán.")
    lines += ["Mức chênh lệch được trình bày ở trên; không khẳng định ý nghĩa thống kê từ 3 seed. "
              "Kết luận giới hạn ở bộ 200 ảnh, split cố định và cấu hình đã chạy; "
              "chưa đo độ nhạy với split hoặc khả năng tổng quát toàn VOC. "
              "Các hướng xử lý là đề xuất, chưa được chạy và không thay thế baseline.",
              "", "Ngưỡng gap 0.15 và IoU 0.05 chỉ dùng gợi ý chẩn đoán trong báo cáo, "
              "không dùng chọn checkpoint, early stopping hoặc thay cấu hình.",
              "", "![Đường cong](curves.png)", "",
              "Thông tin môi trường, cấu hình và hash nguồn: ../experiment.lock.json. "
              "Số liệu từng lớp/tài nguyên: results.csv. "
              "Kết quả đầy đủ: ../results/test_results.json.", ""]
    (output / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Report: {output / 'REPORT.md'}", flush=True)
    return output
