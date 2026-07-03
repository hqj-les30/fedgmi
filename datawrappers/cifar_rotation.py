import torch
import torchvision.datasets as datasets
from torch.utils.data import Dataset
from torchvision import transforms
import torchvision.transforms.functional as TF
from contextlib import contextmanager

import datawrappers.cifar
from utils import path_to_data


class RotationTransform:
    """Apply a fixed rotation to an image."""
    def __init__(self, angle):
        self.angle = angle

    def __call__(self, x):
        return TF.rotate(x, self.angle)


def load_cifar_rotation_data(angle):
    return datasets.CIFAR10(root=path_to_data,
                            train=True,
                            download=False,
                            transform=None)


def load_cifar_rotation_data_dev(angle):
    return datasets.CIFAR10(root=path_to_data,
                            train=False,
                            download=False,
                            transform=transforms.Compose(
                                [RotationTransform(angle), transforms.ToTensor()]))


class CifarRotationLocalBase(Dataset):
    data = None

    def __init__(self, indices):
        self.indices = indices
        self.size = len(self.indices)
        self.aug = False

    def __getitem__(self, item):
        return None, None

    def __len__(self):
        return self.size


class CifarRotationLocal90(CifarRotationLocalBase):
    data = load_cifar_rotation_data(90)
    default_transform = transforms.Compose(
                                [RotationTransform(90), transforms.ToTensor()])
    augment_transform = transforms.Compose([
        transforms.RandomCrop(32, padding=4, padding_mode='reflect'),
        transforms.RandomHorizontalFlip(),
        RotationTransform(90),
        transforms.ToTensor()])

    def __getitem__(self, item):
        if self.aug:
            transform = CifarRotationLocal90.augment_transform
        else:
            transform = CifarRotationLocal90.default_transform

        return transform(CifarRotationLocal90.data[self.indices[item]][0]), CifarRotationLocal90.data[self.indices[item]][1]
    
    @contextmanager
    def augmentation(self):
        self.aug = True
        try:
            yield
        finally:
            self.aug = False

class CifarRotationLocal180(CifarRotationLocalBase):
    data = load_cifar_rotation_data(180)
    default_transform = transforms.Compose(
                                [RotationTransform(180), transforms.ToTensor()])
    augment_transform = transforms.Compose([
        transforms.RandomCrop(32, padding=4, padding_mode='reflect'),
        transforms.RandomHorizontalFlip(),
        RotationTransform(180),
        transforms.ToTensor()])

    def __getitem__(self, item):
        if self.aug:
            transform = CifarRotationLocal180.augment_transform
        else:
            transform = CifarRotationLocal180.default_transform

        return transform(CifarRotationLocal180.data[self.indices[item]][0]), CifarRotationLocal180.data[self.indices[item]][1]
    
    @contextmanager
    def augmentation(self):
        self.aug = True
        try:
            yield
        finally:
            self.aug = False


class CifarRotationDevBase(Dataset):
    data = None

    def __init__(self):
        self.size = 0

    def __getitem__(self, item):
        return None, None

    def __len__(self):
        return self.size


class CifarRotationDev90(CifarRotationDevBase):
    data = load_cifar_rotation_data_dev(90)

    def __init__(self):
        super(CifarRotationDev90, self).__init__()
        self.size = len(CifarRotationDev90.data)

    def __getitem__(self, item):
        return CifarRotationDev90.data[item][0], CifarRotationDev90.data[item][1]

class CifarRotationDev180(CifarRotationDevBase):
    data = load_cifar_rotation_data_dev(180)

    def __init__(self):
        super(CifarRotationDev180, self).__init__()
        self.size = len(CifarRotationDev180.data)

    def __getitem__(self, item):
        return CifarRotationDev180.data[item][0], CifarRotationDev180.data[item][1]


CifarRotationSampler = datawrappers.cifar.CifarSampler
datawrappers.cifar.__create_cifar_indices()
