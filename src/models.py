"""Model construction (B1).

build_backbone(cfg) -> (backbone, feature_dim). backbone(x) returns features (N, feature_dim).
PatchClassifier(backbone, head): image -> logits (N, 10). Used by probe, fine-tuning and XAI.
"""
import torch
import torch.nn as nn


class SmallCNN(nn.Module):
    """M1 (no pretraining). 4 conv stages + global average pooling -> 256 dimensions."""

    def __init__(self, width=32):
        super().__init__()
        chans = [3, width, width * 2, width * 4, width * 8]
        layers = []
        for a, b in zip(chans[:-1], chans[1:]):
            layers += [nn.Conv2d(a, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU(inplace=True),
                       nn.Conv2d(b, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU(inplace=True),
                       nn.MaxPool2d(2)]
        self.features = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.num_features = chans[-1]

    def forward(self, x):
        return self.pool(self.features(x)).flatten(1)


class _OpenClipVisual(nn.Module):
    def __init__(self, visual):
        super().__init__()
        self.visual = visual

    def forward(self, x):
        return self.visual(x)


def _check_norm(cfg, mean, std):
    """Stop if the normalisation expected by the timm/open_clip weights differs from normalize in the config (prevents silent mismatch)."""
    want = cfg["locked"]["normalize_table"][cfg["model"]["normalize"]]
    if mean is None:
        return
    if any(abs(a - b) > 1e-3 for a, b in zip(list(mean) + list(std), want["mean"] + want["std"])):
        raise ValueError(f"normalisation of the weights mean={tuple(mean)} std={tuple(std)} "
                         f"differs from config normalize '{cfg['model']['normalize']}' ({want})")


def build_backbone(cfg, pretrained=True):
    m = cfg["model"]
    lib = m["library"]
    if lib == "timm":
        import timm
        name = f"{m['backbone']}.{m['weights']}"          # built with the weight tag included (requested by D)
        net = timm.create_model(name, pretrained=pretrained, num_classes=0)
        pc = net.pretrained_cfg
        _check_norm(cfg, pc.get("mean"), pc.get("std"))
        dim = net.num_features
    elif lib == "checkpoint":
        import timm
        net = timm.create_model(m["backbone"], pretrained=False, num_classes=0)
        if pretrained:
            sd = torch.load(m["weights"], map_location="cpu")
            sd = sd.get("state_dict", sd)
            missing, unexpected = net.load_state_dict(sd, strict=False)
            if missing or unexpected:
                raise ValueError(f"checkpoint key mismatch: missing={missing[:5]} unexpected={unexpected[:5]}")
        dim = net.num_features
    elif lib == "open_clip":
        import open_clip
        clip, _, _ = open_clip.create_model_and_transforms(m["backbone"], pretrained=m["weights"] if pretrained else None)
        v = clip.visual
        _check_norm(cfg, getattr(v, "image_mean", None), getattr(v, "image_std", None))
        net = _OpenClipVisual(v)
        dim = v.output_dim
    elif lib == "custom":
        if m["backbone"] != "small_cnn":
            raise ValueError(f"no custom backbone '{m['backbone']}'")
        net = SmallCNN()
        dim = net.num_features
    else:
        raise ValueError(f"no model.library '{lib}'")
    if m.get("feature_dim") and m["feature_dim"] != dim:
        raise ValueError(f"model.feature_dim {m['feature_dim']} != actual {dim}")
    return net, dim


class PatchClassifier(nn.Module):
    def __init__(self, backbone, head):
        super().__init__()
        self.backbone, self.head = backbone, head

    def forward(self, x):
        return self.head(self.backbone(x))


def build_classifier(cfg, pretrained=True):
    backbone, dim = build_backbone(cfg, pretrained=pretrained)
    head = nn.Linear(dim, len(cfg["locked"]["classes"]))
    return PatchClassifier(backbone, head)
