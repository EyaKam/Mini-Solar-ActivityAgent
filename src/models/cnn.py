"""Image models for one input branch.

    SmallCNN         : the step 4 model, trained from scratch (baseline A on HMI, CNN on AIA).
    ResNet18Classifier: the pretrained backbone (model B on HMI, encoder on AIA for fusion D).
                        encode(x) returns the 512-number vector that the fusion model uses.

The number of input channels comes from config.yaml:
    AIA only:  len(aia_channels) = 2  (channels 94 and 131)
    HMI only:  len(hmi_channels) = 1  (magnetogram)
"""
import torch
import torchvision
from torch import nn


def conv_block(c_in: int, c_out: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, padding=1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class SmallCNN(nn.Module):
    """Four convolution blocks (256 -> 16 pixels), then average and max pooling.

    Max pooling is kept next to average pooling because flare-related activity is often a small,
    strong area: the strongest response matters, not only the average one.
    """

    def __init__(self, in_channels: int, width: int = 16, dropout: float = 0.3):
        super().__init__()
        c = [in_channels, width, 2 * width, 4 * width, 8 * width]
        self.features = nn.Sequential(*[conv_block(c[i], c[i + 1]) for i in range(4)])
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(2 * c[-1], 1))

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        z = self.features(x)
        return torch.cat([z.mean(dim=(2, 3)), z.amax(dim=(2, 3))], dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.encode(x)).squeeze(1)


class ResNet18Classifier(nn.Module):
    """ResNet-18 with the first convolution adapted to our channel count.

    pretrained=True starts from ImageNet weights. The first layer keeps the average of the RGB filters,
    repeated over our channels and rescaled, so the pretrained features still fire at the start.
    """

    def __init__(self, in_channels: int, pretrained: bool = False, dropout: float = 0.3):
        super().__init__()
        weights = torchvision.models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        net = torchvision.models.resnet18(weights=weights)
        old = net.conv1
        new = nn.Conv2d(in_channels, old.out_channels, kernel_size=7, stride=2, padding=3, bias=False)
        if pretrained:
            with torch.no_grad():
                new.weight.copy_(old.weight.mean(dim=1, keepdim=True).repeat(1, in_channels, 1, 1) * 3 / in_channels)
        net.conv1 = new
        net.fc = nn.Identity()                       # the 512-number vector, without the ImageNet classifier
        self.backbone = net
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(512, 1))

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.encode(x)).squeeze(1)


def build_model(input_name: str, config: dict, arch: str = "cnn", width: int = 16, pretrained: bool = False) -> nn.Module:
    """input_name is 'aia', 'hmi', or 'both' (model C, early fusion: HMI + AIA stacked as channels);
    arch is 'cnn' or 'resnet18'."""
    by_name = {
        "aia": config["aia_channels"],
        "hmi": config["hmi_channels"],
        "both": list(config["hmi_channels"]) + list(config["aia_channels"]),
    }
    channels = by_name[input_name]
    if arch == "cnn":
        return SmallCNN(in_channels=len(channels), width=width)
    if arch == "resnet18":
        return ResNet18Classifier(in_channels=len(channels), pretrained=pretrained)
    raise ValueError(f"unknown arch {arch}")


if __name__ == "__main__":
    # shape check, no data needed
    config = {"aia_channels": ["94", "131"], "hmi_channels": ["magnetogram"]}
    for arch in ("cnn", "resnet18"):
        for name in ("aia", "hmi"):
            m = build_model(name, config, arch=arch)
            x = torch.zeros(4, len(config[f"{name}_channels"]), 256, 256)
            vec = m.encode(x)
            print(f"{arch:9s} {name}: output {tuple(m(x).shape)}, encoder vector {tuple(vec.shape)}, "
                  f"parameters {sum(p.numel() for p in m.parameters())}")