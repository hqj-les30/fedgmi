import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
import copy
from dataclasses import dataclass
from models import set_metrics
import logging
import abc


@dataclass
class ClientSolver:
    batch_size: int
    local_epochs: int
    update_epochs: int
    lossfunc_gen: nn.Module
    lossfunc_tar: nn.Module
    likelihoodfunc: nn.Module
    count_smoother: float
    save_path: str

    @classmethod
    def from_args(cls, args):
        lossfunc_gen, likelihood = set_metrics(args.dataset)
        params = {
            'batch_size': getattr(args, 'batch_size', 256),
            'local_epochs': getattr(args, 'local_epochs', 2),
            'update_epochs': getattr(args, 'update_epochs', 5),
            'lossfunc_gen': lossfunc_gen,
            'lossfunc_tar': nn.CrossEntropyLoss(),
            'likelihoodfunc': likelihood,
            'count_smoother': getattr(args, 'count_smoother', 0.01),
            'save_path': getattr(args, 'path', './result/')
        }
        return cls(**params)


class BaseClient(abc.ABC):
    """Base class holding a client's local dataset and the shared client solver."""
    def __init__(self, ID, ds, solver: ClientSolver, num_classes, tag=''):
        self.ID = ID
        self.tag = tag

        self.ds = ds
        self.num_samples = len(ds)
        self.solver = solver
        self.loader = DataLoader(self.ds, batch_size=self.solver.batch_size, shuffle=True)
        self.num_classes = num_classes

        self.logger = logging.getLogger('Client')

    def attach_to_server(self, server):
        self.tar_model_fn = server.solver.tar_model_fn


class GMIClient(BaseClient):
    """FedGMI client.

    Each client (1) estimates how its local data is split across the mixture
    components (importance weights + per-sample assignment), then (2) updates the
    generative and target models of every component on its own data.
    """
    def __init__(self, ID, ds, solver: ClientSolver, num_classes, tag=''):
        super().__init__(ID, ds, solver, num_classes, tag)

        self.importance_estimated = None
        self.assignment = None

    def attach_to_server(self, server):
        super().attach_to_server(server)
        self.importance_estimated = np.ones((server.num_clusters,)) / server.num_clusters
        self.num_clusters = server.num_clusters

    def estimate_importance_weights(self, device, cluster_gen_vec):
        """Score every local sample under each cluster's generative model.

        Returns (per-sample hard assignment, estimated mixture proportions).
        """
        with torch.no_grad():
            table = torch.zeros((self.num_clusters, self.num_samples))
            start_idx = 0
            nst_cluster_sample_count = [0] * self.num_clusters
            sample_loader = DataLoader(self.ds, batch_size=self.solver.batch_size, shuffle=False)
            models = [copy.deepcopy(model).to(device) for model in cluster_gen_vec]
            for x, y in sample_loader:
                x = x.to(device)
                y = y.to(device)
                for s, cluster in enumerate(models):
                    cluster.eval()
                    out = cluster(x, y)
                    loss = self.solver.likelihoodfunc(out, x, y)

                    table[s][start_idx:start_idx + len(x)] = loss.cpu()
                start_idx += len(x)

            likelihood = torch.nn.functional.softmax(-table / 2, dim=0)
            likelihood = likelihood * torch.tensor(self.importance_estimated).unsqueeze(dim=-1)
            min_loss_idx = torch.argmin(table, axis=0).cpu()
            for s in range(self.num_clusters):
                nst_cluster_sample_count[s] += torch.sum(min_loss_idx == s).item()
            for s in range(self.num_clusters):
                if nst_cluster_sample_count[s] == 0:
                    nst_cluster_sample_count[s] = self.solver.count_smoother * self.num_samples
            importance_estimated = np.array([1.0 * nst / self.num_samples for nst in nst_cluster_sample_count])
            return min_loss_idx, importance_estimated

    def run_local_learning(self, device, global_weights):
        """Train a personal generative model from scratch on the client's full data."""
        model = copy.deepcopy(global_weights)
        model.to(device)
        model.train()
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

        for e in range(self.solver.local_epochs):
            for x, y in self.loader:
                x = x.to(device)
                y = y.to(device)
                out = model(x, y)
                loss = self.solver.lossfunc_gen(out, x, y)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

        model.eval()
        model.to('cpu')
        self.logger.info(f'finished local training for client {self.ID}')
        return model

    def update_gen_model(self, idx, device, cluster_gen_vec):
        """Fine-tune cluster idx's generative model on the samples assigned to it."""
        model = copy.deepcopy(cluster_gen_vec[idx])
        model.to(device)
        model.train()
        optimizer = torch.optim.Adam(model.parameters(), lr=5e-5)
        indexs = torch.argwhere(self.assignment == idx)
        if indexs.sum() == 0:
            self.logger.info(f'client {self.ID} has no data for cluster {idx}, skip gen update')
            return model.state_dict()
        subset = Subset(self.ds, indexs)
        loader = DataLoader(subset, batch_size=self.solver.batch_size, shuffle=True)
        for e in range(self.solver.update_epochs):
            for x, y in loader:
                x = x.to(device)
                y = y.to(device)
                out = model(x, y)
                loss = self.solver.lossfunc_gen(out, x, y)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

        model.eval()
        model.to('cpu')
        self.logger.info(f'finished gen {idx} update for client {self.ID}')
        return model.state_dict()

    def update_tar_model(self, idx, device, cluster_tar_vec):
        """Fine-tune cluster idx's target classifier on the samples assigned to it (with augmentation)."""
        model = copy.deepcopy(cluster_tar_vec[idx])
        model.to(device)
        model.train()
        optimizer = torch.optim.Adam(model.parameters())
        indexs = torch.argwhere(self.assignment == idx)
        if indexs.sum() == 0:
            self.logger.info(f'client {self.ID} has no data for cluster {idx}, skip tar update')
            return model.state_dict()
        subset = Subset(self.ds, indexs)
        loader = DataLoader(subset, batch_size=self.solver.batch_size, shuffle=True)
        with self.ds.augmentation():
            for e in range(self.solver.update_epochs):
                for x, y in loader:
                    x = x.to(device)
                    y = y.to(device)
                    out = model(x)
                    loss = self.solver.lossfunc_tar(out, y)
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()

        model.eval()
        model.to('cpu')
        self.logger.info(f'finished tar {idx} update for client {self.ID}')
        return model.state_dict()
