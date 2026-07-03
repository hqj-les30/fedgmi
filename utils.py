import json
import numpy as np
import torch
from typing import List, Optional, Type, Dict
from functools import lru_cache
import logging
import sys

# Root directory where raw datasets are downloaded / index files cached.
path_to_data = './data'


def parse_devices(device_str: Optional[str]) -> List[torch.device]:
    """Parse a comma-separated GPU id string (e.g. '0,1,2') into torch devices.

    A falsy value defaults to a single 'cuda:0'. CPU is not specially handled.
    """
    if not device_str:
        return [torch.device("cuda:0")]

    devices = []
    for id_str in device_str.split(','):
        id_str = id_str.strip()
        if not id_str:
            continue
        try:
            gpu_id = int(id_str)
        except ValueError:
            raise ValueError(f"Invalid GPU ID '{id_str}'. ID must be an integer.")
        if gpu_id < 0:
            raise ValueError(f"GPU ID {gpu_id} cannot be negative.")
        devices.append(torch.device(f'cuda:{gpu_id}'))

    if not devices:
        raise ValueError("Device string contains no valid device ID.")

    return devices


def setup_logger(log_path, level=logging.INFO):
    """Configure the root logger (idempotent) to write to both file and stdout."""
    logger = logging.getLogger()
    logger.setLevel(level)

    # Clear existing handlers so repeated calls do not duplicate log lines.
    if logger.hasHandlers():
        logger.handlers.clear()

    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )

    try:
        file_handler = logging.FileHandler(log_path, mode='a', encoding='utf-8')
        file_handler.setLevel(level)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    except Exception as e:
        print(f"Failed to set up file logger at {log_path}: {e}")

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(level)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)


# Per-worker GPU id, assigned by task_initializer in multi-GPU mode.
worker_gpu = None


def task_initializer(gpu_queue, log_path):
    """Pool initializer: pop one GPU from the queue and pin this worker to it."""
    global worker_gpu
    try:
        worker_gpu = gpu_queue.get()
        torch.cuda.set_device(worker_gpu)
        setup_logger(log_path)
    except Exception as e:
        print(f"Error in worker initializer: {e}")


def client_task_wrapper(client, task: str, param_dict: Dict = {}):
    """Dispatch a per-client task to the right method, running on the worker's GPU."""
    global worker_gpu
    if worker_gpu is None:
        raise RuntimeError("Worker process has not been initialized with a GPU ID.")

    if task == 'local':
        return client.run_local_learning(worker_gpu, **param_dict)
    if task == 'divide':
        assignment, weight = client.estimate_importance_weights(worker_gpu, **param_dict)
        return assignment, weight
    if task == 'update_gen':
        return [client.update_gen_model(i, worker_gpu, **param_dict) for i in range(client.num_clusters)]
    if task == 'update_tar':
        return [client.update_tar_model(i, worker_gpu, **param_dict) for i in range(client.num_clusters)]


@lru_cache(maxsize=2)
def generate_zero_weights(model_fn: Type[torch.nn.Module]):
    """Return a state-dict-shaped dict of zeros for a model class (cached)."""
    weights = {}
    for key, val in model_fn().state_dict().items():
        weights[key] = torch.zeros(size=val.shape, dtype=torch.float32)
    return weights


def idx2onehot(idx, n):
    """Convert class-index tensor(s) into one-hot encoding of width n."""
    assert torch.max(idx).item() < n

    if idx.dim() == 1:
        idx = idx.unsqueeze(1)
    onehot = torch.zeros(idx.size(0), n).to(idx.device)
    onehot.scatter_(1, idx, 1)
    return onehot
