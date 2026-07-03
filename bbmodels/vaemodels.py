import torch
import torch.nn as nn

from utils import idx2onehot


class Encoder(nn.Module):
    """MLP encoder. Conditioned on the label via one-hot concatenation when conditional=True."""
    def __init__(self, layer_sizes, latent_size, conditional, num_labels):
        super().__init__()

        self.conditional = conditional
        if self.conditional:
            layer_sizes[0] += num_labels

        self.MLP = nn.Sequential()
        for i, (in_size, out_size) in enumerate(zip(layer_sizes[:-1], layer_sizes[1:])):
            self.MLP.add_module(name="L{:d}".format(i), module=nn.Linear(in_size, out_size))
            self.MLP.add_module(name="A{:d}".format(i), module=nn.ReLU())

        self.linear_means = nn.Linear(layer_sizes[-1], latent_size)
        self.linear_log_var = nn.Linear(layer_sizes[-1], latent_size)

        self.num_labels = num_labels

    def forward(self, x, c=None):
        if self.conditional:
            c = idx2onehot(c, n=self.num_labels)
            x = torch.cat((x, c), dim=-1)

        x = self.MLP(x)
        means = self.linear_means(x)
        log_vars = self.linear_log_var(x)
        return means, log_vars


class Decoderlabel(nn.Module):
    """MLP decoder that emits both the reconstruction (x) and a class distribution (y)."""
    def __init__(self, layer_sizes, latent_size, num_labels):
        super().__init__()

        self.MLP = nn.Sequential()
        input_size = latent_size
        layer_sizes[-1] += num_labels
        self.num_labels = num_labels

        for i, (in_size, out_size) in enumerate(zip([input_size] + layer_sizes[:-1], layer_sizes)):
            self.MLP.add_module(name="L{:d}".format(i), module=nn.Linear(in_size, out_size))
            if i + 1 < len(layer_sizes):
                self.MLP.add_module(name="A{:d}".format(i), module=nn.ReLU())

    def forward(self, z, c=None):
        xy = self.MLP(z)
        x = xy[:, :-self.num_labels]
        y = xy[:, -self.num_labels:]
        x = nn.functional.sigmoid(x)
        y = nn.functional.softmax(y, dim=-1)
        return x, y


class VAElabel(nn.Module):
    """Conditional VAE whose decoder also predicts the label."""
    def __init__(self, encoder_layer_sizes, latent_size, decoder_layer_sizes, num_labels):
        super().__init__()

        assert type(encoder_layer_sizes) == list
        assert type(latent_size) == int
        assert type(decoder_layer_sizes) == list

        self.latent_size = latent_size
        self.encoder = Encoder(encoder_layer_sizes, latent_size, conditional=True, num_labels=num_labels)
        self.decoder = Decoderlabel(decoder_layer_sizes, latent_size, num_labels)

    def forward(self, x, c=None):
        if x.dim() > 2:
            x = x.view(-1, 28 * 28)

        means, log_var = self.encoder(x, c)
        z = self.reparameterize(means, log_var)
        recon_x, recon_y = self.decoder(z, c)
        return recon_x, recon_y, means, log_var, z

    def reparameterize(self, mu, log_var):
        std = torch.exp(0.5 * log_var)
        eps = torch.randn_like(std)
        return mu + eps * std

    def inference(self, z, c=None):
        recon_x, recon_y = self.decoder(z)
        return recon_x, recon_y
