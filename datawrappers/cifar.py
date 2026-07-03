import torchvision.datasets as datasets
from torch.utils.data import Dataset
from torchvision import transforms
import numpy as np
from contextlib import contextmanager

from utils import path_to_data


class CifarLocal(Dataset):
    """CIFAR-10 training subset. Augmentation is toggled via the ``aug`` flag."""
    data = datasets.CIFAR10(root=path_to_data,
                            train=True,
                            download=False,
                            transform=None
                            )
    
    default_transform = transforms.ToTensor()
    augment_transform = transforms.Compose([
        transforms.RandomCrop(32, padding=4, padding_mode='reflect'),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor()])

    def __init__(self, indices):
        self.indices = indices
        self.size = len(self.indices)
        self.aug = False

    def __getitem__(self, item):
        if self.aug:
            transform = CifarLocal.augment_transform
        else:
            transform = CifarLocal.default_transform

        return transform(CifarLocal.data[self.indices[item]][0]), CifarLocal.data[self.indices[item]][1]

    def __len__(self):
        return self.size
    
    @contextmanager
    def augmentation(self):
        self.aug = True
        try:
            yield
        finally:
            self.aug = False


class CifarDev(Dataset):
    data = datasets.CIFAR10(root=path_to_data,
                            train=False,
                            download=False,
                            transform=transforms.Compose([transforms.ToTensor()]))

    def __init__(self):
        self.size = len(CifarDev.data)

    def __getitem__(self, item):
        return CifarDev.data[item][0], CifarDev.data[item][1]

    def __len__(self):
        return self.size


class CifarSampler:
    def __init__(self):
        self.indices = np.load(path_to_data + '/cifar_indices.npy', allow_pickle=True)

    def sample(self, class_vec, num_samples):
        samples = list(0 for _ in range(num_samples))
        for i in range(num_samples):
            idx_class = np.random.randint(0, len(class_vec))
            idx_instance = np.random.randint(0, len(self.indices[class_vec[idx_class]]))
            samples[i] = self.indices[class_vec[idx_class]][idx_instance]
        return samples


def __create_cifar_indices():
    from os import path

    if path.exists(path_to_data + '/cifar_indices.npy'):
        return

    train_data = datasets.CIFAR10(root=path_to_data,
                                  train=True,
                                  download=True,
                                  transform=transforms.ToTensor())
    indices = [[] for _ in range(10)]
    for i, (x, y) in enumerate(train_data):
        indices[y].append(i)

    np.save(path_to_data + '/cifar_indices.npy', indices)


__create_cifar_indices()
