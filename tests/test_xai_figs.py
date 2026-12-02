"""D9 훅 점검: 무작위 가중치로 Grad-CAM(SmallCNN·ResNet)과 ViT attention이 (224,224) 지도를 내는지.
python -m pytest tests/test_xai_figs.py  (Colab 또는 torch·timm이 있는 곳에서)"""
import timm
import torch
import torch.nn as nn

from src.models import PatchClassifier, SmallCNN
from src.xai_figs import cam_for, norm01


def _clf(bb, dim):
    return PatchClassifier(bb, nn.Linear(dim, 10)).eval()


def test_cnn_gradcam():
    for m in (_clf(SmallCNN(), 256), _clf(timm.create_model("resnet18", pretrained=False, num_classes=0), 512)):
        cam, kind = cam_for(m, torch.randn(3, 224, 224), 3)
        assert kind == "gradcam" and cam.shape == (224, 224) and cam.min() >= 0 and cam.max() > 0


def test_vit_attention():
    bb = timm.create_model("vit_tiny_patch16_224", pretrained=False, num_classes=0)
    cam, kind = cam_for(_clf(bb, 192), torch.randn(3, 224, 224), 3)
    assert kind == "attention" and cam.shape == (224, 224) and 0 <= float(norm01(cam).max()) <= 1
