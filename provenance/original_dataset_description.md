# Dữ liệu được chọn cho thí nghiệm

Repo chỉ kèm phần ảnh PASCAL VOC 2012 đã dùng trong project, không phải toàn bộ VOC.

| Split | Số ảnh | Danh sách chuẩn |
| --- | --- | --- |
| Train | 700 | `07_fpn_expanded/splits/train.txt` |
| Validation | 30 | `07_fpn_expanded/splits/val.txt` |
| Internal test | 30 | `07_fpn_expanded/splits/test.txt` |

Tổng 760 ảnh JPEG và 760 mask PNG, đặt đúng đường dẫn mà pipeline đang dùng:

```text
01_raw_data/VOCdevkit/VOC2012/
  JPEGImages/<image_id>.jpg
  SegmentationClass/<image_id>.png
  ImageSets/Segmentation/train.txt
  ImageSets/Segmentation/val.txt
```

Ảnh/mask được giữ nguyên byte, kích thước và hệ nhãn VOC. Pipeline remap sang 7
lớp khi đọc; không resize hoặc remap lại các file được đưa vào Git. Manifest ở
`subset_manifest.json` có SHA-256 từng ảnh/mask và danh sách split.

Các thử nghiệm 07, 08 và 09 dùng cùng subset này; toàn bộ 200 ảnh của thử nghiệm
06 được bao gồm. Bộ demo đã lọc riêng nằm ở `02_filtered_dataset_200`.

Các file official `ImageSets/Segmentation` được giữ nguyên để kiểm tra hash/nguồn;
chúng có thể liệt kê ảnh ngoài subset. Dùng các split đã chuẩn bị trong 06/07 để
train/evaluate; không dùng danh sách official làm danh sách ảnh hiện có trong repo.
Muốn chạy kiểm tra yêu cầu toàn bộ official train hoặc tạo split lại từ đầu thì
cần tải bổ sung full VOC.

Nguồn: [PASCAL VOC 2012](http://host.robots.ox.ac.uk/pascal/VOC/voc2012/).
Ảnh và annotation giữ quyền của nguồn gốc. Chia train/validation/test trong project
là internal split, không tương đương official VOC validation benchmark.
