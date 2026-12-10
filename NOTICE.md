# Nguồn và giấy phép

- Kiến trúc áp dụng nhánh semantic của [Panoptic Feature Pyramid Networks, CVPR 2019](https://arxiv.org/abs/1901.02446) trên ResNet50, không chạy RPN/ROI hoặc instance/panoptic heads.
- Data là subset 760 ảnh và semantic masks từ [PASCAL VOC 2012](https://www.robots.ox.ac.uk/~vgg/projects/pascal/VOC/voc2012/). Giữ tên ảnh gốc, split và SHA-256; không kèm toàn bộ VOC archive. Xem điều kiện sử dụng của bộ dữ liệu gốc khi phân phối lại.
- Checkpoint COCO từ [Detectron2 Model Zoo](https://github.com/facebookresearch/detectron2/blob/main/MODEL_ZOO.md), giấy phép CC-BY-SA-3.0. URL, hash và source commit trong [manifest official](models/pretrained/manifest.json).
- Source/config Detectron2 giữ [LICENSE Apache-2.0 gốc](models/pretrained/official_source/LICENSE).
- Ảnh minh họa semantic segmentation được giữ credit IBM trong README; các sơ đồ draw.io do người dùng vẽ lại, các ảnh kết quả được xuất từ thí nghiệm.
- Các module 06–08 là phụ thuộc của code 09 được sao chép để kiểm chứng source hash; folder này không tuyên bố những lượt train 06–08 là thử nghiệm ResNet50.
