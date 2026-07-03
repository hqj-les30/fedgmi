import torch
from torch import nn
from utils import idx2onehot


class Cifar10VaeTiny(nn.Module):
    """Small convolutional conditional VAE for CIFAR-10.

    Low-capacity by design to resist overfitting on the small per-client datasets.
    The decoder also predicts a class distribution from the latent code.
    """
    def __init__(self, latent_dim=32, num_classes=0):
        super().__init__()
        self.latent_dim = latent_dim
        self.n_classes = num_classes

        # Encoder: 3x32x32 -> 16x16x16 -> 32x8x8
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=4, stride=2, padding=1),  # -> (16, 16, 16)
            nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=4, stride=2, padding=1),  # -> (32, 8, 8)
            nn.ReLU(),
            nn.Flatten()  # -> 32 * 8 * 8 = 2048
        )

        self.fc_mu = nn.Linear(32 * 8 * 8 + self.n_classes, latent_dim)
        self.fc_log_var = nn.Linear(32 * 8 * 8 + self.n_classes, latent_dim)

        # Decoder: 32x8x8 -> 16x16x16 -> 3x32x32
        self.decoder_fc = nn.Linear(latent_dim, 32 * 8 * 8)
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(32, 16, kernel_size=4, stride=2, padding=1),  # -> (16, 16, 16)
            nn.ReLU(),
            nn.ConvTranspose2d(16, 3, kernel_size=4, stride=2, padding=1),   # -> (3, 32, 32)
            nn.Sigmoid()
        )

        if self.n_classes > 0:
            self.decoder_label = nn.Linear(self.latent_dim, self.n_classes)

    def reparameterize(self, mu, log_var):
        std = torch.exp(0.5 * log_var)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z):
        recon_x = self.decoder(self.decoder_fc(z).view(-1, 32, 8, 8))
        return recon_x

    def forward(self, x, y):
        h = self.encoder(x)
        if self.n_classes > 0:
            h = torch.cat([h, idx2onehot(y, self.n_classes)], dim=-1)
        mu, log_var = self.fc_mu(h), self.fc_log_var(h)

        z = self.reparameterize(mu, log_var)

        recon_x = self.decode(z)
        if self.n_classes > 0:
            recon_y = self.decoder_label(z)
        return recon_x, recon_y, mu, log_var, z
