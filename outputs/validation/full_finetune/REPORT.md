# Semantic FPN R50 COCO / full_finetune / seed 42

700 native train / 30 validation / 30 internal test; the frozen split and ColorJitter from 08 are reused. Test is not evaluated by this report.

This is a transfer-learning adaptation of the semantic branch of Panoptic FPN (CVPR 2019), not a reproduction of the paper's benchmark or full panoptic task.

Best val mIoU: 69.11%; epoch 14; trained 24 epochs; stop: early_stopping. Trainable parameters: 28,424,007.

| Class | 08 IoU | 09 IoU |
| --- | --- | --- |
| Background | 86.67% | 91.13% |
| Bottle | 75.07% | 76.18% |
| Chair | 31.51% | 51.00% |
| Dining table | 65.40% | 80.87% |
| Potted plant | 62.32% | 79.81% |
| Sofa | 24.51% | 26.17% |
| TV/Monitor | 64.23% | 78.64% |

## Interpretation and next experiment

- Best validation mIoU changed by +10.58 percentage points against matching mode 08.
- Retain the new configuration as a candidate and confirm with additional paired seeds.
- Stopped after 10 epochs without an improvement above 0.001 over the significant reference. Merely increasing max epochs is not the proposed fix.
- Inspect chair/sofa IoU, false foreground regions and object boundaries. If validation plateaus, try backbone LR 3e-5 as one separate experiment; if unstable, return to the initial R50-COCO configuration before another change.
- This transfer trial jointly changes backbone, semantic decoder, COCO pretraining, input normalization and backbone BN policy. It cannot isolate the decoder's effect.

One seed and 30 validation images are exploratory evidence. The source includes official VOC train+val; this is internal validation. A/B freezing comparisons must use the two modes of experiment 09.

![Curves](learning_curves.png)

![Predictions](qualitative_val.png)
