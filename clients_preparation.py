import numpy as np
from torch.utils.data import ConcatDataset
from functools import partial
from typing import List
from contextlib import contextmanager


def get_client_preparation_fn(dataset: str, m: int, mix_mode: str = 'linear'):
    """Return a callable that builds (client_datasets, test_datasets, meta_dict).

    ``m`` is the number of mixture components (clusters), which determines the
    data-splitting scenario for each dataset.
    """
    if dataset == 'MNIST':
        if m == 2:
            return partial(create_clients_mnist_and_mnist_rotation_90, mix_mode=mix_mode)
        if m == 3:
            return partial(create_clients_mnist_rotation_3set, mix_mode=mix_mode)

        raise RuntimeError(f"No such client preparation func for {dataset} / m = {m}")
    if dataset == 'cifar10':
        if m == 2:
            return partial(create_clients_cifar_and_cifar_rotation_90, mix_mode=mix_mode)
        if m == 3:
            return partial(create_clients_cifar_rotation_3set, mix_mode=mix_mode)

        raise RuntimeError(f"No such client preparation func for {dataset} / m = {m}")
    if dataset == 'EMNIST':
        if m == 2:
            return partial(create_clients_letters_lower_and_upper, mix_mode=mix_mode)

        raise RuntimeError(f"No such client preparation func for {dataset} / m = {m}")

    raise RuntimeError(f"Can't find {dataset}")


def _split_count(i, num_clients, num_samples, mix_mode):
    """Number of component-0 samples for client i, given a mixture mode."""
    if mix_mode == "random":
        return int(np.random.rand() * num_samples)
    if mix_mode == "binary":
        return int((0.3 if i < (num_clients / 2) else 0.7) * num_samples)
    if mix_mode == "linear":
        return int((1.0 * i / num_clients + 0.5 / num_clients) * num_samples)
    raise ValueError(f"Unknown mix_mode {mix_mode}")


def create_clients_mnist_and_mnist_rotation_90(num_clients=10, mix_mode='linear'):
    """2-component MNIST scenario: clean digits vs. 90-degree rotations."""
    from datawrappers.mnist_rotation import MnistRotationLocal90, MnistRotationDev90, MnistRotationSampler
    from datawrappers.mnist import MnistLocal, MnistSampler, MnistDev

    num_samples_min = 400
    num_samples_max = 501

    mnist_sampler = MnistSampler()
    mnist_rotation_sampler = MnistRotationSampler()
    client_vec = []
    mixture_vec = []
    for i in range(num_clients):
        num_samples = np.random.randint(num_samples_min, num_samples_max)
        num_samples_mnist = _split_count(i, num_clients, num_samples, mix_mode)
        num_samples_mnist_rotation = num_samples - num_samples_mnist
        mnist_ds = MnistLocal(mnist_sampler.sample(class_vec=range(10), num_samples=num_samples_mnist))
        mnist_rotation_ds = MnistRotationLocal90(
            mnist_rotation_sampler.sample(class_vec=range(10), num_samples=num_samples_mnist_rotation))
        client_vec.append(ConcatDataset([mnist_ds, mnist_rotation_ds]))
        mixture_vec.append([num_samples_mnist, num_samples_mnist_rotation, num_samples])

    test_mnist_ds = MnistDev()
    test_mnist_rotation_ds = MnistRotationDev90()

    param_dict = {
        'ds_description': '(2) Full mnist and full mnist-rotation-90',
        'num_clusters': 2,
        'num_classes': 10,
        'data_shape': (1, 28, 28),
        'num_clients': num_clients,
        'num_samples_min': num_samples_min,
        'num_samples_max': num_samples_max,
        'num_samples_test_each': len(test_mnist_ds),
        'mixture': {}
    }
    for k, client in enumerate(client_vec):
        param_dict['mixture']['client_' + str(k)] = mixture_vec[k]

    return client_vec, [test_mnist_ds, test_mnist_rotation_ds], param_dict


def create_clients_letters_lower_and_upper(num_clients=10, mix_mode='linear'):
    """2-component EMNIST scenario: lowercase vs. uppercase letters."""
    from datawrappers.letters_lower import LettersLowerLocal, LettersLowerSampler, LettersLowerDev, \
        LettersLowerDevSampler
    from datawrappers.letters_upper import LettersUpperLocal, LettersUpperSampler, LettersUpperDev, \
        LettersUpperDevSampler

    num_samples_min = 400
    num_samples_max = 501
    num_dev_samples = 20000

    lower_sampler = LettersLowerSampler()
    upper_sampler = LettersUpperSampler()
    client_vec = []
    mixture_vec = []
    for i in range(num_clients):
        num_samples = np.random.randint(num_samples_min, num_samples_max)
        num_samples_lower = _split_count(i, num_clients, num_samples, mix_mode)
        num_samples_upper = num_samples - num_samples_lower
        lower_ds = LettersLowerLocal(lower_sampler.sample(class_vec=range(26), num_samples=num_samples_lower))
        upper_ds = LettersUpperLocal(upper_sampler.sample(class_vec=range(26), num_samples=num_samples_upper))
        client_vec.append(AugmentableConcatDataset([lower_ds, upper_ds]))
        mixture_vec.append([num_samples_lower, num_samples_upper, num_samples])

    lower_dev_sampler = LettersLowerDevSampler()
    upper_dev_sampler = LettersUpperDevSampler()
    test_lower_ds = LettersLowerDev(lower_dev_sampler.sample(range(26), num_dev_samples))
    test_upper_ds = LettersUpperDev(upper_dev_sampler.sample(range(26), num_dev_samples))

    param_dict = {
        'ds_description': '(2) 26 lowercase and 26 uppercase alphabet letters',
        'num_clusters': 2,
        'num_classes': 26,
        'data_shape': (1, 28, 28),
        'num_clients': num_clients,
        'num_samples_min': num_samples_min,
        'num_samples_max': num_samples_max,
        'num_samples_test': 'lower = {}, upper = {}'.format(num_dev_samples, num_dev_samples),
        'mixture': {}
    }
    for k, client in enumerate(client_vec):
        param_dict['mixture']['client_' + str(k)] = mixture_vec[k]

    return client_vec, [test_lower_ds, test_upper_ds], param_dict


def create_clients_cifar_and_cifar_rotation_90(num_clients=20, mix_mode='linear'):
    """2-component CIFAR-10 scenario: clean images vs. 90-degree rotations."""
    from datawrappers.cifar_rotation import CifarRotationLocal90, CifarRotationDev90, CifarRotationSampler
    from datawrappers.cifar import CifarLocal, CifarSampler, CifarDev

    num_samples_min = 500
    num_samples_max = 601

    cifar_sampler = CifarSampler()
    cifar_rotation_sampler = CifarRotationSampler()
    client_vec = []
    mixture_vec = []
    for i in range(num_clients):
        num_samples = np.random.randint(num_samples_min, num_samples_max)
        num_samples_cifar = _split_count(i, num_clients, num_samples, mix_mode)
        num_samples_cifar_rotation = num_samples - num_samples_cifar
        cifar_ds = CifarLocal(cifar_sampler.sample(class_vec=range(10), num_samples=num_samples_cifar))
        cifar_rotation_ds = CifarRotationLocal90(
            cifar_rotation_sampler.sample(class_vec=range(10), num_samples=num_samples_cifar_rotation))
        client_vec.append(AugmentableConcatDataset([cifar_ds, cifar_rotation_ds]))
        mixture_vec.append([num_samples_cifar, num_samples_cifar_rotation, num_samples])

    test_cifar_ds = CifarDev()
    test_cifar_rotation_ds = CifarRotationDev90()

    param_dict = {
        'ds_description': '(2) Full cifar and full cifar-rotation-90',
        'num_clusters': 2,
        'num_classes': 10,
        'data_shape': (3, 32, 32),
        'num_clients': num_clients,
        'num_samples_min': num_samples_min,
        'num_samples_max': num_samples_max,
        'num_samples_test_each': len(test_cifar_ds),
        'mixture': {}
    }
    for k, client in enumerate(client_vec):
        param_dict['mixture']['client_' + str(k)] = mixture_vec[k]

    return client_vec, [test_cifar_ds, test_cifar_rotation_ds], param_dict


def create_clients_mnist_rotation_3set(num_clients=10, mix_mode='linear'):
    """3-component MNIST scenario: 0 / 90 / 180 degree rotations."""
    from datawrappers.mnist_rotation import (MnistRotationLocal90, MnistRotationLocal180,
                                             MnistRotationDev90, MnistRotationDev180,
                                             MnistRotationSampler)
    from datawrappers.mnist import MnistLocal, MnistSampler, MnistDev

    num_samples_min = 600
    num_samples_max = 701

    mnist_sampler = MnistSampler()
    mnist_rotation_sampler = MnistRotationSampler()
    client_vec = []
    mixture_vec = []
    for i in range(num_clients):
        num_samples = np.random.randint(num_samples_min, num_samples_max)
        # Split num_samples into 3 random proportions.
        frac_vec = [0., 1.]
        for _ in range(2):
            frac_vec.append(np.random.rand())
        frac_vec.sort()
        frac_vec = [frac_vec[j] - frac_vec[j - 1] for j in [1, 2, 3]]
        num_samples_mnist0 = int(frac_vec[0] * num_samples)
        num_samples_mnist90 = int(frac_vec[1] * num_samples)
        num_samples_mnist180 = num_samples - num_samples_mnist0 - num_samples_mnist90
        mnist0_ds = MnistLocal(mnist_sampler.sample(class_vec=range(10), num_samples=num_samples_mnist0))
        mnist90_ds = MnistRotationLocal90(
            mnist_rotation_sampler.sample(class_vec=range(10), num_samples=num_samples_mnist90))
        mnist180_ds = MnistRotationLocal180(
            mnist_rotation_sampler.sample(class_vec=range(10), num_samples=num_samples_mnist180))
        client_vec.append(ConcatDataset([mnist0_ds, mnist90_ds, mnist180_ds]))
        mixture_vec.append([num_samples_mnist0, num_samples_mnist90, num_samples_mnist180, num_samples])

    test_mnist0_ds = MnistDev()
    test_mnist90_ds = MnistRotationDev90()
    test_mnist180_ds = MnistRotationDev180()

    param_dict = {
        'ds_description': '(3) Full mnist rotations -0 -90 -180, sizes allocated randomly',
        'num_clusters': 3,
        'num_classes': 10,
        'data_shape': (1, 28, 28),
        'num_clients': num_clients,
        'num_samples_min': num_samples_min,
        'num_samples_max': num_samples_max,
        'num_samples_test_each': len(test_mnist0_ds),
        'mixture': {}
    }
    for k, client in enumerate(client_vec):
        param_dict['mixture']['client_' + str(k)] = mixture_vec[k]

    return client_vec, [test_mnist0_ds, test_mnist90_ds, test_mnist180_ds], param_dict


def create_clients_cifar_rotation_3set(num_clients=10, mix_mode='linear'):
    """3-component CIFAR-10 scenario: 0 / 90 / 180 degree rotations."""
    from datawrappers.cifar_rotation import (CifarRotationLocal90, CifarRotationDev90, CifarRotationLocal180,
                                             CifarRotationDev180, CifarRotationSampler)
    from datawrappers.cifar import CifarLocal, CifarSampler, CifarDev

    num_samples_min = 700
    num_samples_max = 801

    cifar_sampler = CifarSampler()
    cifar_rotation_sampler = CifarRotationSampler()
    client_vec = []
    mixture_vec = []

    for i in range(num_clients):
        num_samples = np.random.randint(num_samples_min, num_samples_max)
        frac_vec = [0., 1.]
        for _ in range(2):
            frac_vec.append(np.random.rand())
        frac_vec.sort()
        frac_vec = [frac_vec[j] - frac_vec[j - 1] for j in [1, 2, 3]]
        num_samples_cifar0 = int(frac_vec[0] * num_samples)
        num_samples_cifar90 = int(frac_vec[1] * num_samples)
        num_samples_cifar180 = num_samples - num_samples_cifar0 - num_samples_cifar90
        cifar_ds = CifarLocal(cifar_sampler.sample(class_vec=range(10), num_samples=num_samples_cifar0))
        cifar_90_ds = CifarRotationLocal90(
            cifar_rotation_sampler.sample(class_vec=range(10), num_samples=num_samples_cifar90))
        cifar_180_ds = CifarRotationLocal180(
            cifar_rotation_sampler.sample(class_vec=range(10), num_samples=num_samples_cifar180))
        client_vec.append(AugmentableConcatDataset([cifar_ds, cifar_90_ds, cifar_180_ds]))
        mixture_vec.append([num_samples_cifar0, num_samples_cifar90, num_samples_cifar180, num_samples])

    test_cifar0_ds = CifarDev()
    test_cifar90_ds = CifarRotationDev90()
    test_cifar180_ds = CifarRotationDev180()

    param_dict = {
        'ds_description': '(3) Full cifar rotations -0 -90 -180, sizes allocated randomly',
        'num_clusters': 3,
        'num_classes': 10,
        'data_shape': (3, 32, 32),
        'num_clients': num_clients,
        'num_samples_min': num_samples_min,
        'num_samples_max': num_samples_max,
        'num_samples_test_each': len(test_cifar0_ds),
        'mixture': {}
    }

    for k, client in enumerate(client_vec):
        param_dict['mixture']['client_' + str(k)] = mixture_vec[k]

    return client_vec, [test_cifar0_ds, test_cifar90_ds, test_cifar180_ds], param_dict


class AugmentableConcatDataset(ConcatDataset):
    """A ConcatDataset whose children share a toggleable augmentation flag.

    ``with ds.augmentation():`` turns augmentation on for all children inside the
    block and restores it afterwards.
    """
    def __init__(self, datasets: List):
        super().__init__(datasets)
        for ds in self.datasets:
            if not hasattr(ds, 'aug'):
                raise TypeError("Every dataset in AugmentableConcatDataset must have an 'aug' attribute.")

    @contextmanager
    def augmentation(self):
        for subset in self.datasets:
            subset.aug = True
        try:
            yield
        finally:
            for subset in self.datasets:
                subset.aug = False
