"""Small CNN for one input branch (Person 2 owns the AIA variant, Person 1 the HMI variant).

The model takes a tensor of shape (batch, channels, H, W) and returns one logit per sample.
The number of input channels comes from config.yaml, so the same class serves:
    - AIA only:  len(aia_channels)  = 2   (channels 94 and 131)
    - HMI only:  len(hmi_channels)  = 1   (magnetogram)
"""
import torch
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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.features(x)
        z = torch.cat([z.mean(dim=(2, 3)), z.amax(dim=(2, 3))], dim=1)
        return self.head(z).squeeze(1)


def build_model(input_name: str, config: dict, width: int = 16) -> SmallCNN:
    """input_name is 'aia' or 'hmi'. Reads the channel count from the shared config."""
    channels = {"aia": config["aia_channels"], "hmi": config["hmi_channels"]}[input_name]
    return SmallCNN(in_channels=len(channels), width=width)


if __name__ == "__main__":
    # quick shape check, no data needed
    config = {"aia_channels": ["94", "131"], "hmi_channels": ["magnetogram"]}
    for name in ("aia", "hmi"):
        m = build_model(name, config)
        x = torch.zeros(4, len(config[f"{name}_channels"]), 256, 256)
        print(name, "output", tuple(m(x).shape), "parameters", sum(p.numel() for p in m.parameters()))
