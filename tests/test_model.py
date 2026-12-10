"""Model equations, transfer, freeze and native data contracts. Run only on explicit check."""
from contextlib import ExitStack
from pathlib import Path
import pickle
import sys
import tempfile
import unittest
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F
from torchvision.ops.misc import FrozenBatchNorm2d
from semantic_segmentation_head import data
from semantic_segmentation_head import experiment
from semantic_segmentation_head.model import build_model, load_coco
from semantic_segmentation_head.pretrained import MODEL_PATH, verify_assets
from fpn_experiment.training import build_optimizer
torch.set_num_threads(1)
class OfficialModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = build_model(mode="head_only", seed=42, weights_path=MODEL_PATH).eval()

    def test_all_shared_weights_loaded_and_only_classifier_reinitialized(self):
        result = self.model.pretrained_transfer
        self.assertEqual(result["loaded_tensors"], 302)
        self.assertEqual(result["reinitialized"], ["head.classifier.weight", "head.classifier.bias"])
        self.assertEqual(self.model.head.classifier.weight.shape, (7, 128, 1, 1))
        self.assertEqual(sum(p.numel() for p in self.model.parameters()), 28424007)

    def test_pretrained_forward_matches_independent_official_weight_equations(self):
        # Read raw official names directly, independently of destination_key().
        with MODEL_PATH.open("rb") as stream:
            raw = pickle.load(stream, encoding="latin1")["model"]
        weights = {key: torch.as_tensor(value) for key, value in raw.items()}

        def conv(x, name, stride=1, padding=0, norm=False):
            x = F.conv2d(x, weights[name + ".weight"], weights.get(name + ".bias"),
                         stride=stride, padding=padding)
            if norm:
                prefix = name + ".norm."
                scale = weights[prefix + "weight"] * torch.rsqrt(weights[prefix + "running_var"] + 1e-5)
                bias = weights[prefix + "bias"] - weights[prefix + "running_mean"] * scale
                x = x * scale[None, :, None, None] + bias[None, :, None, None]
            return x

        x = torch.linspace(-110, 110, 3 * 64 * 96).reshape(1, 3, 64, 96)
        with torch.no_grad():
            current = F.max_pool2d(F.relu(conv(x, "backbone.bottom_up.stem.conv1", 2, 3, True)), 3, 2, 1)
            reference = []
            for stage, count in zip(range(2, 6), (3, 4, 6, 3)):
                for block in range(count):
                    prefix = f"backbone.bottom_up.res{stage}.{block}."
                    stride = 2 if stage > 2 and block == 0 else 1
                    skip = conv(current, prefix + "shortcut", stride, norm=True) if prefix + "shortcut.weight" in weights else current
                    value = F.relu(conv(current, prefix + "conv1", stride, norm=True))
                    value = F.relu(conv(value, prefix + "conv2", padding=1, norm=True))
                    current = F.relu(conv(value, prefix + "conv3", norm=True) + skip)
                reference.append(current)
            actual = self.model.extract_features(x)
            for expected, value in zip(reference, actual):
                torch.testing.assert_close(value, expected, atol=5e-4, rtol=1e-4)
            pyramid = [None] * 4
            top = conv(reference[3], "backbone.fpn_lateral5")
            pyramid[3] = conv(top, "backbone.fpn_output5", padding=1)
            for level in (2, 1, 0):
                top = conv(reference[level], f"backbone.fpn_lateral{level + 2}") + F.interpolate(top, scale_factor=2, mode="nearest")
                pyramid[level] = conv(top, f"backbone.fpn_output{level + 2}", padding=1)
            for expected, value in zip(pyramid, self.model.head.fpn(actual)):
                torch.testing.assert_close(value, expected, atol=5e-4, rtol=1e-4)
            fused = None
            for level in range(4):
                value = pyramid[level]
                for step in range(max(1, level)):
                    prefix = f"sem_seg_head.p{level + 2}.{2 * step}"
                    value = conv(value, prefix, padding=1)
                    value = F.relu(F.group_norm(value, 32, weights[prefix + ".norm.weight"], weights[prefix + ".norm.bias"], 1e-5))
                    if level:
                        value = F.interpolate(value, scale_factor=2, mode="bilinear", align_corners=False)
                fused = value if fused is None else fused + value
            expected = F.conv2d(fused, self.model.head.classifier.weight, self.model.head.classifier.bias)
            torch.testing.assert_close(self.model.head(actual), expected, atol=5e-4, rtol=1e-4)

    def test_forward_retains_native_shape_and_is_finite(self):
        with torch.no_grad():
            for h, w in ((64, 96), (65, 97)):
                result = self.model(torch.zeros(1, 3, h, w))
                self.assertEqual(result.shape, (1, 7, h, w))
                self.assertTrue(torch.isfinite(result).all())

    def test_modes_start_identically_and_optimizer_covers_intended_parameters(self):
        full = build_model(mode="full_finetune", seed=42, weights_path=MODEL_PATH)
        for name, tensor in self.model.state_dict().items():
            self.assertTrue(torch.equal(tensor, full.state_dict()[name]), name)
        head = self.model.train()
        self.assertFalse(head.backbone.training)
        self.assertTrue(head.head.training)
        self.assertTrue(all(not p.requires_grad for p in head.backbone.parameters()))
        self.assertTrue(all(p.requires_grad for p in head.head.parameters()))
        self.assertTrue(all(p.requires_grad for p in full.parameters()))
        self.assertFalse(any(isinstance(layer, torch.nn.BatchNorm2d) for layer in full.modules()))
        self.assertEqual(sum(isinstance(layer, FrozenBatchNorm2d) for layer in full.modules()), 53)
        self.assertEqual(sum(p.numel() for p in head.parameters() if p.requires_grad), 4969095)
        manifest = {"actual_train_count": 700}
        with patch("fpn_experiment.runtime.environment", return_value={}):
            for mode, model in (("head_only", head), ("full_finetune", full)):
                optimizer = build_optimizer(model, experiment.make_config(mode, manifest))
                optimized = {id(p) for group in optimizer.param_groups for p in group["params"]}
                expected = {id(p) for p in model.parameters() if p.requires_grad}
                self.assertEqual(optimized, expected)
        self.model.eval()

    def test_incomplete_transfer_is_rejected(self):
        with MODEL_PATH.open("rb") as stream:
            payload = pickle.load(stream, encoding="latin1")
        del payload["model"]["backbone.fpn_lateral2.weight"]
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "incomplete.pkl"
            with path.open("wb") as stream:
                pickle.dump(payload, stream)
            with self.assertRaisesRegex(ValueError, "Incomplete pretrained transfer"):
                load_coco(self.model, path)


class DataAndProtocolTests(unittest.TestCase):
    def test_bgr_preprocessing_mask_flip_and_padding(self):
        with tempfile.TemporaryDirectory() as temp, ExitStack() as stack:
            root = Path(temp)
            (root / "JPEGImages").mkdir()
            (root / "SegmentationClass").mkdir()
            Image.new("RGB", (23, 17), (10, 20, 30)).save(root / "JPEGImages/a.jpg")
            mask = np.zeros((17, 23), dtype=np.uint8)
            mask[:, 5:10], mask[0, 0] = 5, 255
            Image.fromarray(mask).save(root / "SegmentationClass/a.png")
            stack.enter_context(patch.object(data.color, "VOC", root))
            stack.enter_context(patch.object(data.native, "VOC", root))
            stack.enter_context(patch.object(data.color, "sample_color_parameters", return_value={"applied": False}))
            with Image.open(root / "JPEGImages/a.jpg") as image:
                rgb = np.array(image)[0, 0]
            expected = torch.tensor(rgb[::-1].copy(), dtype=torch.float32) - torch.tensor(data.PIXEL_MEAN)
            for training in (False, True):
                actual = data.CocoDataset(["a"], training=training, epoch=3)[0]
                previous = data.color.ColorDataset(["a"], training=training, epoch=3)[0]
                torch.testing.assert_close(actual["image"][:, 4, 4], expected, atol=3e-5, rtol=0)
                self.assertTrue(torch.equal(actual["target"], previous["target"]))
                self.assertEqual(actual["image"].shape, (3, 17, 23))
            batch = next(iter(data.loader(["a"], [dict(image_id="a", width=23, height=17)], torch.Generator())))
            self.assertTrue(torch.all(batch["images"][:, :, 17:, :] == 0))
            self.assertTrue(torch.all(batch["targets"][:, 17:, :] == 255))

