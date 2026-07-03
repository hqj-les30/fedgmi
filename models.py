"""Model definitions for FedGMI.

Each dataset is paired with:
  - a generative model (conditional VAE) used to infer the mixture components, and
  - a target model (classifier) that specializes on its assigned component.
``set_model_fn`` and ``set_metrics`` expose the per-dataset pair to the rest of the codebase.
"""
import torch
import torch.nn as nn
import bbmodels.vaemodels as vaemodels
import bbmodels.cifarvaemodel as cifarvaemodel
import bbmodels.lettersvaemodel as lettersvaemodel
from typing import Type, Tuple


class MnistMLP(nn.Module):
    """Target classifier for MNIST."""
    def __init__(self):
        super(MnistMLP, self).__init__()
        self.in_size = 28 * 28
        self.hidden_size = 200
        self.out_size = 10
        self.net = nn.Sequential(
            nn.Linear(in_features=self.in_size, out_features=self.hidden_size),
            nn.ReLU(),
            nn.Linear(in_features=self.hidden_size, out_features=self.out_size),
            nn.Softmax(dim=2)
        )

        for m in self.modules():
            if type(m) == nn.Linear:
                nn.init.xavier_normal_(m.weight)

    def forward(self, batch):
        return torch.squeeze(self.net(batch))


class LettersCNN(nn.Module):
    """Target classifier for EMNIST letters."""
    def __init__(self):
        super(LettersCNN, self).__init__()
        self.kernel_conv = (5, 5)
        self.kernel_pool = (2, 2)
        self.channel1 = 32
        self.channel2 = 64
        self.conv_out_size = self.channel2 * 7 * 7
        self.fc_size = 512
        self.out_size = 26

        self.conv = nn.Sequential(
            nn.Conv2d(in_channels=1, out_channels=self.channel1, kernel_size=self.kernel_conv, padding=2),
            nn.MaxPool2d(kernel_size=self.kernel_pool),
            nn.Conv2d(in_channels=self.channel1, out_channels=self.channel2, kernel_size=self.kernel_conv, padding=2),
            nn.MaxPool2d(kernel_size=self.kernel_pool)
        )
        self.fc = nn.Sequential(
            nn.Linear(in_features=self.conv_out_size, out_features=self.fc_size),
            nn.Linear(in_features=self.fc_size, out_features=self.out_size),
            nn.ReLU(),
            nn.Softmax(dim=1)
        )

        for m in self.modules():
            if type(m) == nn.Conv2d:
                nn.init.kaiming_uniform_(m.weight)
            elif type(m) == nn.Linear:
                nn.init.xavier_normal_(m.weight)

    def forward(self, batch):
        out1 = self.conv(batch.view(-1, 1, 28, 28)).view(-1, self.conv_out_size)
        return self.fc(out1)


class Cifar10CnnModel(nn.Module):
    """Target classifier for CIFAR-10."""
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),  # output: 64 x 16 x 16

            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.Conv2d(128, 128, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),  # output: 128 x 8 x 8

            nn.Conv2d(128, 256, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),  # output: 256 x 4 x 4

            nn.Flatten(),
            nn.Linear(256 * 4 * 4, 1024),
            nn.ReLU(),
            nn.Linear(1024, 512),
            nn.ReLU(),
            nn.Linear(512, 10))

        for m in self.modules():
            if type(m) == nn.Conv2d:
                nn.init.kaiming_uniform_(m.weight)
            elif type(m) == nn.Linear:
                nn.init.xavier_normal_(m.weight)

    def forward(self, xb):
        return self.network(xb)


class MNISTVaeModel(nn.Module):
    """Conditional VAE generative model for MNIST."""
    def __init__(self):
        super(MNISTVaeModel, self).__init__()
        self.latent_size = 10
        self.vae = vaemodels.VAElabel(
            encoder_layer_sizes=[784, 256],
            latent_size=self.latent_size,
            decoder_layer_sizes=[256, 784],
            num_labels=10
        )

    def forward(self, x, y):
        out = self.vae(x, y)
        return out

    def generate(self, z):
        recon_x, recon_y = self.vae.inference(z)
        label = recon_y.argmax(dim=-1)
        return recon_x, label


class EMNISTVaeModel(nn.Module):
    """Convolutional conditional VAE generative model for EMNIST letters."""
    def __init__(self):
        super(EMNISTVaeModel, self).__init__()
        self.latent_size = 48
        self.vae = lettersvaemodel.EmnistVaeMid(latent_dim=self.latent_size, num_classes=26)

    def forward(self, x, y):
        x = x.reshape(-1, 1, 28, 28)
        out = self.vae(x, y)
        return out

    def generate(self, z):
        recon_x = self.vae.decode(z)
        label = self.vae.decoder_label(z)
        label = torch.argmax(label, dim=-1)
        return recon_x, label


class CifarVaeModel(nn.Module):
    """Convolutional conditional VAE generative model for CIFAR-10."""
    def __init__(self):
        super(CifarVaeModel, self).__init__()
        self.latent_size = 24
        self.vae = cifarvaemodel.Cifar10VaeTiny(latent_dim=self.latent_size, num_classes=10)

    def forward(self, x, y):
        out = self.vae(x, y)
        return out

    def generate(self, z):
        recon_x = self.vae.decode(z)
        label = self.vae.decoder_label(z)
        label = torch.argmax(label, dim=-1)
        return recon_x, label


class VAELabelLoss2(nn.Module):
    """Training loss for the conditional VAE: reconstruction + KL (instance & aggregate) + label CE."""
    def __init__(self, prop=10.0):
        super(VAELabelLoss2, self).__init__()
        self.prop = prop

    def forward(self, vaeoutput, x, label):
        recon_x, recon_y, mean, log_var, z = vaeoutput

        mse = torch.nn.functional.mse_loss(
            recon_x.view(recon_x.size(0), -1), x.view(x.size(0), -1), reduction='sum') / x.size(0)
        kld_I = -0.5 * torch.sum(1 + log_var - log_var.exp(), dim=-1).mean()
        meanbar = torch.mean(mean, dim=0)
        varbar = torch.mean((z - meanbar.unsqueeze(dim=0)).pow(2))
        kld_G = -0.5 * torch.sum(1 + torch.log(varbar) - meanbar.pow(2) - varbar.exp())
        ce = torch.nn.functional.cross_entropy(recon_y, label, reduction='mean')

        loss = mse + kld_G + 1.0 * kld_I + self.prop * ce
        return loss


class Likelihood(nn.Module):
    """Per-sample negative log-likelihood used to score samples against each cluster model."""
    def __init__(self, label=True, prop=10.0):
        super(Likelihood, self).__init__()
        self.label = label
        self.prop = prop

    def forward(self, vaeoutput, x, label, sample_wise=False):
        recon_x, recon_y, mean, log_var, z = vaeoutput
        mse = torch.nn.functional.binary_cross_entropy(
            recon_x.view(recon_x.size(0), -1), x.view(x.size(0), -1), reduction='none').sum(dim=-1)
        if self.label:
            ce = torch.nn.functional.cross_entropy(recon_y, label, reduction='none')
            mse = mse + self.prop * ce
        return mse


def set_model_fn(dataset: str) -> Tuple[Type[nn.Module], Type[nn.Module]]:
    """Return (generative_model_cls, target_model_cls) for a given dataset."""
    if dataset == 'MNIST':
        return MNISTVaeModel, MnistMLP

    if dataset == 'cifar10':
        return CifarVaeModel, Cifar10CnnModel

    if dataset == 'EMNIST':
        return EMNISTVaeModel, LettersCNN

    raise RuntimeError(f"No model for {dataset}")


def set_metrics(dataset='cifar10', label=True) -> Tuple[nn.Module, nn.Module]:
    """Return (vae training loss, vae likelihood) for a given dataset."""
    p = 10.0 if dataset == 'cifar10' else 10.0
    return VAELabelLoss2(prop=p), Likelihood(label, prop=p)
