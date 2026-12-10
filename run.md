# Chạy Semantic_Segmentation_Head

Project đã được tổ chức lại và không cần thư mục `reproduction`. Cả hai README báo cáo và đường dẫn ảnh `./assets/...` được giữ nguyên.

## Cấu trúc

```text
Semantic_Segmentation_Head/
  README.md / README_EN.md       Báo cáo tiếng Việt và tiếng Anh
  assets/                       Hình và sơ đồ trong README
  src/semantic_segmentation_head/
    paths.py                    Đường dẫn tập trung
    model.py                    Kiến trúc chung cho A/B
    data.py / native_data.py     DataLoader, BGR, padding và batch native
    color_data.py               ColorJitter và flip
    training.py / experiment.py Train, resume, early stopping và lock
    report.py / cli.py          Report, test, predict và lệnh chạy
  src/fpn_experiment/            Các tiện ích optimizer, metrics, checkpoint/RNG
  data/VOC2012/                 760 ảnh gốc + 760 mask
  data/splits/                  700 train / 30 val / 30 test, giữ split gốc
  models/pretrained/            COCO checkpoint + source/config official
  models/head_only/             Best/last + config/history/status của A
  models/full_finetune/          Best/last + config/history/status của B
  configs/archived/              Lock huấn luyện 09 gốc, giữ nguyên byte
  outputs/validation/           Report và ảnh validation gốc
  outputs/test/                 Metric test, report và ảnh minh họa gốc
  outputs/comparison/           Đồ thị và ảnh so sánh A/B
  outputs/predictions/           Ảnh xuất bởi lệnh predict
  provenance/                   Source/lock lịch sử và bản ghi chuyển cấu trúc
  tests/                        Test file, mô hình, chuyển trọng số và data
```

`provenance/` chứa bằng chứng lịch sử nhỏ, không chứa các bản checkpoint trùng. Module `models/semantic_model.py` là entry tương thích cho kiến trúc chung; phần triển khai nằm tại [src/semantic_segmentation_head/model.py](src/semantic_segmentation_head/model.py). Không cần trọng số ResNet18 để chạy bài 09.

## Môi trường

Dùng venv đã có torch/torchvision; không cần cài lại nếu đã đủ dependencies. Khi tạo môi trường mới:

```powershell
cd F:\resnet18_voc_seg\Semantic_Segmentation_Head
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e .
```

Python >= 3.10; CPU float32, 8 threads, seed 42. [pyproject.toml](pyproject.toml) và [requirements.txt](requirements.txt) khai báo dependencies; [requirements.lock.txt](requirements.lock.txt) lưu phiên bản môi trường gốc để đối chiếu. Source Detectron2 và license nằm dưới `models/pretrained/official_source/`.

## Xem kết quả đã lưu

```powershell
python run.py summary --mode both
python run.py status --mode both
```

Test mIoU A = 60,31%, B = 62,11%; fwIoU A = 77,46%, B = 76,57%. Điểm thuộc checkpoint chọn bằng validation, epoch 29 và 14. Xem [artifacts.md](artifacts.md) để mở report và checkpoint.

## Xuất đủ 30 validation và 30 test cho cả A/B

```powershell
python -u run.py predict --run archived --mode both --split val --limit 30
python -u run.py predict --run archived --mode both --split test --limit 30
```

Kết quả: `outputs/predictions/archived/<val hoặc test>/<head_only hoặc full_finetune>/`. Mỗi ảnh có `*_mask.png` (nhãn 0–6) và `*_overlay.png` (mask màu phủ ảnh); provenance được lưu trong thư mục split. Lệnh giữ batch policy của toàn split và cắt padding trước argmax. Nó không train hay tính điểm test mới. Các ảnh đã xuất trước lúc chuyển cấu trúc được giữ nguyên.

## Report và test

```powershell
python -u run.py report --mode both
python -u run.py test --mode both
```

`report` tạo lại đồ thị và ảnh validation dưới `outputs/validation/`. `test` dùng kết quả đã lưu khi hash checkpoint/source/data/split khớp; khi chưa có cache thì đánh giá đủ 30 ảnh và lưu vào `outputs/test/`. Hai lệnh không viết lại README. Muốn xem nhanh số có sẵn dùng `summary`.

## Train mới và resume

```powershell
python run.py prepare
python -u run.py train --mode both --seed 42
python -u run.py train --mode both --seed 42 --resume
```

`prepare` tạo lock mới theo source đã tổ chức và môi trường hiện tại, không nạp model hay train. Lượt mới lưu checkpoint tại `models/new/<mode>/`, lock tại `models/new/experiment.lock.json`; kết quả mới ở `outputs/new/`. Giữ nguyên hyperparameter, split và kiến trúc 09. Khi train, technical preflight dùng model tạm có backward rồi bỏ; sau đó chạy A và B tuần tự, tối đa 50 epoch, patience 10. Resume yêu cầu cùng code, môi trường, data và config của chính lượt mới.

```powershell
python run.py status --run new --mode both
python -u run.py report --run new --mode both
python -u run.py test --run new --mode both
python run.py summary --run new --mode both
python -u run.py predict --run new --mode both --split test --limit 30
```

Không dùng checkpoint gốc đã hoàn tất để kéo dài train. Config và hashes bên trong best/last gốc được giữ nguyên; code sau chuyển cấu trúc được ghi hash riêng trong [layout_migration.json](provenance/layout_migration.json), không giả nhận đó là hash source huấn luyện cũ.

## Kiểm tra khi bạn muốn chạy

```powershell
python run.py verify
python run.py check
```

`verify` chỉ đọc file và đối chiếu hash. `check` chạy test của cấu trúc mới, công thức chuyển trọng số chính thức, forward tensor nhỏ, freeze/optimizer và preprocessing; không train trên dataset. Đợt tổ chức lại chỉ kiểm tra file, cú pháp và đường dẫn, không tự chạy train, predict hoặc bộ test có forward.

## Chuyển folder lên Git

Data, checkpoint, source và ảnh đều nằm trong folder này. Giữ nguyên `assets/` khi đẩy hai README lên Git. File checkpoint lớn có thể cần Git LFS hoặc release archive; `.gitignore` của repo cha đang bỏ qua các file trọng số. Không có thao tác push tự động trong đợt tổ chức lại.
