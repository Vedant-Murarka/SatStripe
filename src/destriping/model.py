import torch
from torch import nn
from torch.nn import functional as F


class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.GroupNorm(8, out_channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.GroupNorm(8, out_channels),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class DestripingUNet(nn.Module):
    """Predicts a stripe residual and a pixelwise stripe-confidence map."""

    def __init__(self, in_channels: int = 1, base_channels: int = 32) -> None:
        super().__init__()
        self.enc1 = ConvBlock(in_channels, base_channels)
        self.enc2 = ConvBlock(base_channels, base_channels * 2)
        self.enc3 = ConvBlock(base_channels * 2, base_channels * 4)
        self.bottleneck = ConvBlock(base_channels * 4, base_channels * 8)
        self.pool = nn.MaxPool2d(2)
        self.dec3 = ConvBlock(base_channels * 8 + base_channels * 4, base_channels * 4)
        self.dec2 = ConvBlock(base_channels * 4 + base_channels * 2, base_channels * 2)
        self.dec1 = ConvBlock(base_channels * 2 + base_channels, base_channels)
        self.stripe_head = nn.Conv2d(base_channels, 1, 1)
        self.mask_head = nn.Conv2d(base_channels, 1, 1)

    @staticmethod
    def _up(x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return torch.cat((x, skip), dim=1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        b = self.bottleneck(self.pool(e3))
        d3 = self.dec3(self._up(b, e3))
        d2 = self.dec2(self._up(d3, e2))
        d1 = self.dec1(self._up(d2, e1))
        return self.stripe_head(d1), self.mask_head(d1)


class ProfileBlock(nn.Module):
    def __init__(self, channels: int, dilation: int) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv1d(channels, channels, 5, padding=2 * dilation, dilation=dilation),
            nn.GroupNorm(8, channels),
            nn.SiLU(inplace=True),
            nn.Conv1d(channels, channels, 3, padding=1),
            nn.GroupNorm(8, channels),
        )
        self.activation = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.activation(x + self.layers(x))


class ProfileCNN(nn.Module):
    """Predicts vertical stripe corrections from a 1D column-intensity profile."""

    def __init__(self, base_channels: int = 32) -> None:
        super().__init__()
        self.input = nn.Sequential(
            nn.Conv1d(1, base_channels, 5, padding=2),
            nn.GroupNorm(8, base_channels),
            nn.SiLU(inplace=True),
        )
        self.blocks = nn.Sequential(
            ProfileBlock(base_channels, 1),
            ProfileBlock(base_channels, 2),
            ProfileBlock(base_channels, 4),
        )
        self.stripe_head = nn.Conv1d(base_channels, 1, 1)
        self.mask_head = nn.Conv1d(base_channels, 1, 1)

    def forward(self, column_profile: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        features = self.blocks(self.input(column_profile))
        stripe = self.stripe_head(features)
        stripe = stripe - stripe.mean(dim=-1, keepdim=True)
        return stripe, self.mask_head(features)


class PeriodicProfileCNN(nn.Module):
    """ProfileCNN constrained to repeat a zero-mean correction every period lines."""

    def __init__(self, period: int = 10, base_channels: int = 32) -> None:
        super().__init__()
        if period < 2:
            raise ValueError("period must be at least 2")
        self.period = period
        self.profile_model = ProfileCNN(base_channels=base_channels)

    def forward(self, column_profile: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        raw_stripe, mask_logits = self.profile_model(column_profile)
        phase_values = torch.stack(
            [raw_stripe[..., phase::self.period].mean(dim=-1) for phase in range(self.period)],
            dim=-1,
        )
        phase_values = phase_values - phase_values.mean(dim=-1, keepdim=True)
        phase_index = torch.arange(raw_stripe.shape[-1], device=raw_stripe.device) % self.period
        stripe = phase_values.index_select(-1, phase_index)
        return stripe, mask_logits
