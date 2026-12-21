import torch
import torch.nn as nn
import torch.nn.functional as F


class DepthAutoEncoder(nn.Module):
    """CNN autoencoder for reconstructing a single depth frame."""

    def __init__(self, image_shape=(55, 85), latent_dim=32, in_channels=1):
        super().__init__()
        h, w = int(image_shape[0]), int(image_shape[1])
        self.image_shape = (h, w)
        self.latent_dim = int(latent_dim)
        self.in_channels = int(in_channels)
        activation = nn.ELU()

        self.encoder_conv = nn.Sequential(
            nn.Conv2d(self.in_channels, 32, kernel_size=5, padding=2),
            activation,
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            activation,
            nn.MaxPool2d(kernel_size=2, stride=2),
        )

        with torch.no_grad():
            dummy = torch.zeros(1, self.in_channels, h, w)
            conv_out = self.encoder_conv(dummy)
        self._conv_shape = tuple(conv_out.shape[1:])
        conv_flat_dim = int(conv_out.numel())

        self.encoder_fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(conv_flat_dim, self.latent_dim),
            activation,
        )
        self.decoder_fc = nn.Sequential(
            nn.Linear(self.latent_dim, conv_flat_dim),
            activation,
        )
        self.decoder_conv = nn.Sequential(
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),
            activation,
            nn.ConvTranspose2d(32, self.in_channels, kernel_size=4, stride=2, padding=1),
        )

    def forward(self, depth):
        if depth.dim() == 3:
            depth = depth.unsqueeze(1)
        if depth.dim() != 4:
            raise ValueError(f"DepthAutoEncoder expects [B,1,H,W] or [B,H,W], got {tuple(depth.shape)}")
        if depth.shape[1] != self.in_channels:
            raise ValueError(f"DepthAutoEncoder expects {self.in_channels} channels, got {depth.shape[1]}")

        latent = self.encoder_fc(self.encoder_conv(depth))
        decoded = self.decoder_fc(latent).view(depth.shape[0], *self._conv_shape)
        recon = self.decoder_conv(decoded)
        if recon.shape[-2:] != depth.shape[-2:]:
            recon = F.interpolate(
                recon,
                size=depth.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )
        return recon
