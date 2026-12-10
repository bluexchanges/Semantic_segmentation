"""Compatibility entry for the shared ResNet50 Semantic FPN architecture."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from semantic_segmentation_head.model import (
    Pyramid, SemanticBlock, SemanticHead, ResNet50SemanticFPN,
    destination_key, load_coco, build_model,
)
