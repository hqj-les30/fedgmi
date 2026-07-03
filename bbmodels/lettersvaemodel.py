import torch
from torch import nn
from utils import idx2onehot


class EmnistVaeMid(nn.Module):
    """Convolutional conditional VAE for EMNIST letters (28x28 grayscale)."""
    def __init__(self, latent_dim=64, num_classes=0):
        super().__init__()
        self.latent_dim = latent_dim
        self.n_classes = num_classes

        # -------- Encoder --------
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=4, stride=2, padding=1),   # 28x28 -> 14x14
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1),  # 14x14 -> 7x7
            nn.ReLU(),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=0), # 7x7 -> 3x3
            nn.ReLU(),
            nn.Flatten()
        )

        enc_dim = 128 * 3 * 3 + self.n_classes
        self.fc_mu = nn.Linear(enc_dim, latent_dim)
        self.fc_log_var = nn.Linear(enc_dim, latent_dim)

        # -------- Decoder --------
        self.decoder_fc = nn.Linear(latent_dim, 128 * 3 * 3)
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(128, 64, kernel_size=3, stride=2),   # 3x3 -> 7x7
            nn.ReLU(),
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1), # 7x7 -> 14x14
            nn.ReLU(),
            nn.ConvTranspose2d(32, 1, kernel_size=4, stride=2, padding=1),  # 14x14 -> 28x28
            nn.Sigmoid()
        )

        if self.n_classes > 0:
            self.decoder_label = nn.Linear(self.latent_dim, self.n_classes)

    def forward(self, x, y=None):
        h = self.encoder(x)

        if self.n_classes > 0 and y is not None:
            h = torch.cat([h, idx2onehot(y, self.n_classes)], dim=-1)

        mu, log_var = self.fc_mu(h), self.fc_log_var(h)
        z = self.reparameterize(mu, log_var)

        recon_x = self.decode(z)

        if self.n_classes > 0:
            recon_y = self.decoder_label(z)
            return recon_x, recon_y, mu, log_var, z
        else:
            return recon_x, mu, log_var, z

    def reparameterize(self, mu, log_var):
        std = torch.exp(0.5 * log_var)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z):
        h = self.decoder_fc(z).view(-1, 128, 3, 3)
        return self.decoder(h)