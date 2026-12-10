# Semantic FPN R50 COCO / head_only / seed 42

700 native train / 30 validation / 30 internal test; the frozen split and ColorJitter from 08 are reused. Test is not evaluated by this report.

This is a transfer-learning adaptation of the semantic branch of Panoptic FPN (CVPR 2019), not a reproduction of the paper's benchmark or full panoptic task.

Best val mIoU: 72.18%; epoch 29; trained 39 epochs; stop: early_stopping. Trainable parameters: 4,969,095.

| Class | 08 IoU | 09 IoU |
| --- | --- | --- |
| Background | unavailable | 92.54% |
| Bottle | unavailable | 78.34% |
| Chair | unavailable | 59.56% |
| Dining table | unavailable | 75.64% |
| Potted plant | unavailable | 83.14% |
| Sofa | unavailable | 27.32% |
| TV/Monitor | unavailable | 88.71% |

## Interpretation and next experiment

- No completed experiment 08 run exists for this mode; no cross-architecture gain is claimed.
- Stopped after 10 epochs without an improvement above 0.001 over the significant reference. Merely increasing max epochs is not the proposed fix.
- Inspect chair/sofa IoU, false foreground regions and object boundaries. If validation plateaus, try backbone LR 3e-5 as one separate experiment; if unstable, return to the initial R50-COCO configuration before another change.
- This transfer trial jointly changes backbone, semantic decoder, COCO pretraining, input normalization and backbone BN policy. It cannot isolate the decoder's effect.

One seed and 30 validation images are exploratory evidence. The source includes official VOC train+val; this is internal validation. A/B freezing comparisons must use the two modes of experiment 09.

![Curves](learning_curves.png)

![Predictions](qualitative_val.png)
