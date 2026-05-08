import torch
import torch.nn as nn


class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, use_bn: bool = False, dropout: float = 0.0):
        super().__init__()
        layers = [
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        ]
        if use_bn:
            layers.append(nn.BatchNorm2d(out_channels))
        if dropout > 0:
            layers.append(nn.Dropout2d(dropout))
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        return self.block(x)


class DeconvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, use_bn: bool = False, dropout: float = 0.0):
        super().__init__()
        layers = [
            nn.ConvTranspose2d(in_channels, out_channels, kernel_size=2, stride=2),
            nn.ReLU(inplace=True),
        ]
        if use_bn:
            layers.append(nn.BatchNorm2d(out_channels))
        if dropout > 0:
            layers.append(nn.Dropout2d(dropout))
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        return self.block(x)


class SODNet(nn.Module):
    def __init__(
        self,
        base_channels: int = 32,
        depth: int = 4,
        use_bn: bool = False,
        dropout: float = 0.0,
    ):
        super().__init__()
        if depth not in (3, 4):
            raise ValueError("depth must be 3 or 4")

        channels = [base_channels, base_channels * 2, base_channels * 4]
        if depth == 4:
            channels.append(base_channels * 8)

        self.encoders = nn.ModuleList()
        in_ch = 3
        for ch in channels:
            self.encoders.append(ConvBlock(in_ch, ch, use_bn=use_bn, dropout=dropout))
            in_ch = ch
        self.pool = nn.MaxPool2d(2, 2)

        decoder_channels = list(reversed(channels))
        self.decoders = nn.ModuleList()
        for i in range(len(decoder_channels) - 1):
            self.decoders.append(
                DeconvBlock(
                    decoder_channels[i],
                    decoder_channels[i + 1],
                    use_bn=use_bn,
                    dropout=dropout,
                )
            )

        self.head = nn.Conv2d(decoder_channels[-1], 1, kernel_size=1)
        self.activation = nn.Sigmoid()

    def forward(self, x):
        for i, enc in enumerate(self.encoders):
            x = enc(x)
            if i < len(self.encoders) - 1:
                x = self.pool(x)

        for dec in self.decoders:
            x = dec(x)

        x = self.head(x)
        return self.activation(x)
