"""D9 hook check: with random weights, Grad-CAM (SmallCNN, ResNet) and ViT attention return (224,224) maps.
python -m pytest tests/test_xai_figs.py  (on Colab or wherever torch and timm are installed)"""
import timm
import torch
import torch.nn as nn

from src.models import PatchClassifier, SmallCNN, _OpenClipVisual
from src.xai_figs import cam_for, clip_attn_weights, norm01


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


def test_clip_attention():
    import open_clip
    v = open_clip.create_model("ViT-B-16-quickgelu").visual.eval()       # random weights, no download
    cam, kind = cam_for(_clf(_OpenClipVisual(v), v.output_dim), torch.randn(3, 224, 224), 3)
    assert kind == "attention" and cam.shape == (224, 224)
    a = v.transformer.resblocks[-1].attn                                 # the manual computation equals the module output
    y = torch.randn(1, 197, 768)
    with torch.no_grad():
        w, val = clip_attn_weights(a, y)
        assert torch.allclose(a.out_proj((w @ val).transpose(1, 2).reshape(y.shape)), a(y), atol=1e-4)
