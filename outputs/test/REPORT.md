# Final internal test / Semantic FPN R50 COCO / seed 42

Best checkpoints selected using validation only. No tuning is performed on test results.

| Mode | Test mIoU | Test pixel accuracy | Test loss |
| --- | --- | --- | --- |
| head_only | 60.31% | 85.98% | 0.6755 |
| full_finetune | 62.11% | 85.87% | 0.7876 |

| Class | head_only | full_finetune |
| --- | --- | --- |
| Background | 87.78% | 86.74% |
| Bottle | 73.82% | 81.06% |
| Chair | 12.89% | 27.26% |
| Dining table | 52.97% | 55.64% |
| Potted plant | 66.02% | 66.77% |
| Sofa | 45.23% | 29.71% |
| TV/Monitor | 83.43% | 87.59% |

Only 30 internal test images and one seed. Source includes official VOC train+val; not an official VOC validation benchmark.
