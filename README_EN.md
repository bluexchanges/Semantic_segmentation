# Exploring ResNet50 Feature Transfer for Object Semantic Segmentation

## I. Introduction

Convolutional neural networks (CNNs) extract features from images through multiple layers, producing feature maps with different resolutions and levels of semantic information. Can we reuse these learned features by replacing only the output head for a new task?

In this homework, we use a pretrained ResNet network to segment objects in images.

## II. Experiments

We use ResNet50 with Semantic FPN, initializing the backbone, FPN, and semantic branch from a Panoptic FPN checkpoint pretrained on COCO. The final prediction layer is newly initialized for seven classes. Our dataset contains 760 images selected from the public PASCAL VOC 2012 training and validation sets, covering six object classes: **bottle, chair, dining table, potted plant, sofa, and TV/monitor**. All other classes are mapped to background, forming a seven-class segmentation task; label 255 is ignored. The dataset is divided into **700 training images, 30 validation images, and 30 internal test images**, each with a corresponding label mask.

<p align="center">
  <img src="./assets/voc_examples.png" width="900" alt="Two VOC 2012 images with ground-truth mask overlays illustrating six object classes and ignored regions" />
  <br>
  <em>Figure 1. Sample images and their ground-truth masks. Each color represents a class; magenta indicates ignored regions, while background pixels retain the original image colors.</em>
</p>

Images retain their original dimensions and are padded when forming batches. Training uses horizontal flipping and mild ColorJitter. Before entering the network, images are converted to BGR and normalized according to the COCO checkpoint. We compare two training modes on the same dataset: **A**, freezing ResNet50 and training the FPN and semantic head; and **B**, fine-tuning both the backbone and head. FrozenBN in the backbone remains fixed in both modes. Both use AdamW, seed 42, a maximum batch size of eight images, and up to 50 epochs, with early stopping based on validation mIoU.

Segmentation performance is evaluated using the intersection over union between predicted and ground-truth masks:

$$
IoU_c = \frac{TP_c}{TP_c + FP_c + FN_c}.
$$

| Metric | Calculation and interpretation |
| :--- | :--- |
| **mIoU** | The average IoU across all seven classes, with equal weight for each class. Validation mIoU is used to select the best checkpoint. |
| **fwIoU** | The average IoU weighted by each class's pixel frequency in the ground truth. Classes with more pixels contribute more to the score. |

fwIoU is calculated over all seven classes, including background:

$$
\mathrm{fwIoU} = \sum_{c=0}^{6} \frac{n_c}{N} \, \mathrm{IoU}_c,
\qquad N = \sum_{c=0}^{6} n_c.
$$

Here, `n_c` is the number of ground-truth pixels belonging to class `c`, and `N` is the total number of valid pixels in the evaluation set. TP, FP, and FN denote correctly predicted pixels of a class, pixels incorrectly assigned to that class, and missed pixels of that class, respectively. Label 255 is ignored. Metrics are aggregated across the entire evaluation set rather than averaging per-image IoUs. The loss is the mean cross-entropy over valid pixels.

Intuitively, deeper layers encode richer semantic information. In our initial experiments, we used the output of the final convolutional block of a ResNet backbone as input to a segmentation head to predict pixel labels. We then explored incorporating features from earlier layers through FPN. Both freezing the backbone and fine-tuning the backbone together with the head were investigated. Although results improved across versions, predictions still missed some object regions and confused classes, particularly chairs and sofas. As the network becomes deeper, spatial resolution decreases, making object boundaries and fine details harder to recover.

We therefore explored the semantic segmentation branch of [Panoptic Feature Pyramid Networks](https://arxiv.org/abs/1901.02446). This architecture combines features from multiple FPN levels, bringing together semantic and spatial information to predict a class for every pixel.

<p align="center">
  <img src="./assets/semantic_segmentation.png" width="1000" alt="A street photograph on the left and a semantic segmentation mask on the right, with the same color assigned to regions of the same class" />
  <br>
  <em>Figure 2. Semantic segmentation example: the original image on the left and its class label map on the right. Regions belonging to the same class, such as cars, share the same color.</em>
</p>

Source for Figure 2: [IBM — What is image segmentation?](https://www.ibm.com/think/topics/image-segmentation).

## III. Feature Pyramid Network

Deep features help the network recognize image content, but their low resolution makes object locations and boundaries harder to preserve. Earlier layers retain more spatial detail but contain less semantic information. Feature Pyramid Network (FPN) combines these complementary features to produce useful representations at multiple resolutions.

In this project, we use ResNet50 with the semantic segmentation branch described in [Panoptic Feature Pyramid Networks](https://arxiv.org/abs/1901.02446). The processing flow consists of feature extraction, feature pyramid construction, and feature fusion for pixel-wise prediction.

**a) Bottom-up pathway**

The bottom-up pathway is the forward pass through the ResNet50 backbone. As an image passes through successive stages, feature maps become smaller while their representations become more semantically expressive. Instead of using only the final output, FPN extracts features from four stages, denoted **C2–C5**. This allows the network to use spatial information from earlier layers together with semantic information from deeper layers.

<p align="center">
  <img src="./assets/bottom_up_drawio.png" width="520" alt="ResNet50 bottom-up pathway showing its stages and C2–C5 feature outputs" />
</p>

*Diagram 3. Components of each ResNet50 stage. Stride indicates the cumulative downsampling factor relative to the input. Zero padding is shown separately for clarity but is implemented within the 7×7 convolution.*

Both the Conv Block and Identity Block (ID Block) use a main branch consisting of **Conv 1×1 → Conv 3×3 → Conv 1×1**, followed by addition with a shortcut branch and ReLU. A Conv Block uses a 1×1 convolution in the shortcut to match spatial dimensions or channel counts, whereas an ID Block preserves the shortcut unchanged. Experiment 09 uses FrozenBN for normalization in the backbone.

**b) Top-down pathway and lateral connections**

The **top-down pathway** starts from the deepest features and progressively increases their resolution, propagating semantic information to earlier levels. At each level, a **lateral connection** applies a 1×1 convolution to the corresponding bottom-up features to match the channel count, then adds them to the top-down features. This combines spatial detail with the semantic representation from deeper layers.

The merged features are denoted **M**. Each M is propagated to the next finer level and also passes through a 3×3 convolution to produce an output **P**. The resulting **P2–P5** pyramid has 256 channels at every level, with different spatial resolutions.

<p align="center">
  <img src="./assets/top_down_drawio.png" width="900" alt="Top-down pathway and lateral connections: merging at M5–M2 and producing P5–P2" />
</p>

*Diagram 4. Horizontal paths connect backbone features to pyramid outputs P; the vertical path carries top-down features. Plus signs indicate element-wise addition.*

## IV. Segmentation Head

For object segmentation, the segmentation head receives P2–P5 features from FPN and produces a prediction for every pixel. It combines information at different resolutions to identify regions belonging to the six object classes and background, generating a seven-class segmentation mask.

<p align="center">
  <img src="./assets/semantic_head_drawio.png" width="1100" alt="Panoptic FPN semantic branch: four FPN levels are convolved and upsampled to 128 channels at one-quarter resolution, summed, and mapped to C classes" />
  <br>
  <em>Segmentation head overview: four FPN levels are aligned to a common resolution, fused, and used to predict a class for every pixel. In this project, C = 7.</em>
</p>

Redrawn from Figure 3 of [Panoptic Feature Pyramid Networks](https://arxiv.org/abs/1901.02446), with C = 7 for this task.

**a) Multi-scale feature processing**

The head processes the four P2–P5 feature maps through separate branches. Each block consists of **Conv 3×3 → GroupNorm → ReLU**: the convolution learns features for segmentation, GroupNorm normalizes them, and ReLU introduces nonlinearity. The first block in each branch reduces the channel count from 256 to 128.

The branches use **bilinear interpolation** to increase resolution after each block when needed. P2 keeps its resolution, while P3, P4, and P5 require one, two, and three ×2 upsampling steps, respectively. All four branches therefore produce 128-channel feature maps at one-quarter of the input resolution.

**b) Feature aggregation**

The aligned outputs are combined through **element-wise addition** to form a shared feature map. This step brings together information from the different FPN levels for dense prediction across the image. The fused representation retains 128 channels at one-quarter resolution.

<p align="center">
  <img src="./assets/feature_aggregation_drawio.png" width="850" alt="Four semantic branches align their features to 128 channels at one-quarter resolution before element-wise addition" />
</p>

*Diagram 5. Convolution and upsampling blocks align the four FPN levels to a common size before fusion.*

**c) Pixel-wise prediction**

The fused features pass through a **1×1 convolution** to generate seven score maps, corresponding to the six object classes and background. **Bilinear upsampling by a factor of four** restores these maps to the input resolution. Softmax converts class scores into probabilities at each pixel, and the class with the highest probability is selected to produce a label mask with values 0–6.

In the implementation, padded regions are cropped before applying argmax directly to the logits. This produces the same labels as applying softmax followed by argmax.

The output mask identifies the image regions belonging to each object class. For visualization, each class is assigned a color and overlaid on the original image to show predicted locations, shapes, and boundaries. Objects of the same class share the same label in the mask.

<p align="center">
  <img src="./assets/pixel_prediction_drawio.png" width="450" alt="Pixel-wise prediction through 1×1 convolution, bilinear ×4 upsampling, softmax, label mask generation, and output visualization" />
</p>

*Diagram 6. Generating a seven-class segmentation mask and displaying the result on the original image.*

Editable draw.io diagrams: [Bottom-up](./assets/Bottom%20pathway.drawio.svg), [Top-down](./assets/Top-down%20pathway.drawio.svg), [Semantic head](./assets/Semantic%20Segmentation%20Head.drawio.svg), [Feature aggregation](./assets/Feature%20aggregation.drawio.svg), and [Pixel-wise prediction](./assets/Pixel-wise%20prediction.drawio.svg).

## V. Results

We compare **head-only training** and **full fine-tuning**, using the checkpoint with the highest validation mIoU from each run. Final performance is evaluated on **30 internal test images**, including background and ignoring label 255. Validation is used for checkpoint selection, while the test set is used to report final performance.

**a) Quantitative results**

| Mode | Validation mIoU | Test mIoU | Test fwIoU | Test loss | Checkpoint epoch |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Head-only | **72.18%** | 60.31% | **77.46%** | 0.6755 | 29 |
| Full fine-tuning | 69.11% | **62.11%** | 76.57% | 0.7876 | 14 |

| Class | Test IoU — Head-only | Test IoU — Full fine-tuning |
| :--- | ---: | ---: |
| Background | **87.78%** | 86.74% |
| Bottle | 73.82% | **81.06%** |
| Chair | 12.89% | **27.26%** |
| Dining table | 52.97% | **55.64%** |
| Potted plant | 66.02% | **66.77%** |
| Sofa | **45.23%** | 29.71% |
| TV/Monitor | 83.43% | **87.59%** |

**b) Training curves**

<p align="center">
  <img src="./assets/results_ab_learning_curves.png" width="1100" alt="Comparison of 09A and 09B: training and validation mIoU, validation loss, and the train–validation mIoU gap across epochs" />
  <br>
  <em>Figure 3. Training histories for A and B. In the mIoU plot, dashed lines show evaluation on the training set and solid lines show validation results. The mIoU gap is expressed in percentage points.</em>
</p>

**c) Segmentation results**

<p align="center">
  <img src="./assets/results_ab_test_segmentation.png" width="1100" alt="Four test images arranged in columns: original image, ground truth, 09A head-only prediction, and 09B full fine-tuning prediction" />
  <br>
  <em>Figure 4. Prediction comparison on the first four images in the fixed test list.</em>
</p>

**d) Comparison with the paper**

| Model | Backbone | Evaluation data | Classes | mIoU |
| :--- | :--- | :--- | ---: | ---: |
| Paper — Semantic FPN | ResNet-101-FPN | Cityscapes validation | 19 | 77.7% |
| Paper — Semantic FPN | ResNeXt-101-FPN | Cityscapes validation | 19 | 79.1% |
| This project — Head-only | ResNet50-FPN | VOC subset, 30 internal test images | 7 | 60.31% |
| This project — Full fine-tuning | ResNet50-FPN | VOC subset, 30 internal test images | 7 | 62.11% |

Reference: [Panoptic Feature Pyramid Networks](https://arxiv.org/html/1901.02446v2#S4.SS2), Table 1(a).

## References

1. A. Kirillov, R. Girshick, K. He, and P. Dollár. [Panoptic Feature Pyramid Networks](https://arxiv.org/abs/1901.02446). CVPR, 2019.
2. T.-Y. Lin et al. [Feature Pyramid Networks for Object Detection](https://arxiv.org/abs/1612.03144). CVPR, 2017.
3. PASCAL VOC. [The PASCAL Visual Object Classes Challenge 2012 (VOC2012)](https://www.robots.ox.ac.uk/~vgg/projects/pascal/VOC/voc2012/).
4. T.-Y. Lin et al. [Microsoft COCO: Common Objects in Context](https://arxiv.org/abs/1405.0312). ECCV, 2014.
5. FAIR. [Detectron2 Model Zoo](https://github.com/facebookresearch/detectron2/blob/main/MODEL_ZOO.md). Source of the `panoptic_fpn_R_50_3x` checkpoint.
6. K. He, X. Zhang, S. Ren, and J. Sun. [Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385). CVPR, 2016.
7. J. Long, E. Shelhamer, and T. Darrell. [Fully Convolutional Networks for Semantic Segmentation](https://arxiv.org/abs/1411.4038). CVPR, 2015. Source of the mIoU and fwIoU definitions.
