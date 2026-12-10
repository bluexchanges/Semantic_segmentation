# Data, source, model và kết quả

- [Báo cáo tiếng Việt](README.md), [báo cáo tiếng Anh](README_EN.md), [hướng dẫn chạy](run.md).
- [Source kiến trúc](src/semantic_segmentation_head/model.py), [data adapter](src/semantic_segmentation_head/data.py), [native batching](src/semantic_segmentation_head/native_data.py), [engine](src/semantic_segmentation_head/training.py), [report/test](src/semantic_segmentation_head/report.py), [CLI](src/semantic_segmentation_head/cli.py).
- [700 train](data/splits/train.txt), [30 validation](data/splits/val.txt), [30 test](data/splits/test.txt), [split manifest](data/splits/prepared.json), [source index](data/splits/source_index.json), [data manifest](data/subset_manifest.json).
- [COCO checkpoint](models/pretrained/model_final_c10459.pkl), [manifest official](models/pretrained/manifest.json).
- A: [best.pt](models/head_only/best.pt), [last.pt](models/head_only/last.pt), [config](models/head_only/config.json), [history](models/head_only/history.json).
- B: [best.pt](models/full_finetune/best.pt), [last.pt](models/full_finetune/last.pt), [config](models/full_finetune/config.json), [history](models/full_finetune/history.json).
- [Lock 09 gốc](configs/archived/experiment.lock.json), [bản ghi chuyển cấu trúc](provenance/layout_migration.json), [manifest project](bundle_manifest.json).
- [Validation A](outputs/validation/head_only/REPORT.md), [validation B](outputs/validation/full_finetune/REPORT.md), [test report](outputs/test/REPORT.md).
- [Test metrics A](outputs/test/head_only/metrics.json), [test metrics B](outputs/test/full_finetune/metrics.json), [fwIoU và pixel test](outputs/comparison/test_statistics.json).
- [Đồ thị A/B](assets/results_ab_learning_curves.png), [ảnh test A/B](assets/results_ab_test_segmentation.png).

Ảnh gốc nằm ở `data/VOC2012/JPEGImages`, mask VOC gốc ở `data/VOC2012/SegmentationClass`; code remap sang bảy lớp khi đọc. Ảnh xuất đủ tập nằm ở `outputs/predictions/archived/val/` và `outputs/predictions/archived/test/`. Source/lock lịch sử lưu tại `provenance/`, phục vụ đối chiếu chứ không phải code được import lúc chạy.
