import torch
from torch.utils.data import DataLoader, Dataset, Subset
import torch.nn as nn
from typing import Tuple, List, Optional
import numpy as np
from collections import defaultdict


def _resolve_device(gpu):
    """Pick the explicit device, otherwise fall back to the worker's pinned GPU."""
    if gpu:
        return gpu
    from utils import worker_gpu
    return worker_gpu


def evaluate_recons(
    model: nn.Module,
    dataset: Dataset,
    gpu: torch.device,
    loss_fn: nn.Module,
    batch_size: int = 512
) -> float:
    """Average reconstruction loss of a generative model over the dataset."""
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    device = _resolve_device(gpu)
    model.to(device)
    model.eval()

    total_loss = 0.0
    total_samples = 0

    with torch.no_grad():
        for inputs, labels in loader:
            inputs = inputs.to(device)
            labels = labels.to(device)
            outputs = model(inputs, labels)
            loss = loss_fn(outputs, inputs, labels)

            num_samples_in_batch = inputs.size(0)
            total_loss += loss.item() * num_samples_in_batch
            total_samples += num_samples_in_batch

    average_loss = total_loss / total_samples
    return round(average_loss, 4)


def evaluate_classfication(
    model: nn.Module,
    dataset: Dataset,
    gpu: torch.device,
    loss_fn: nn.Module,
    batch_size: int = 512
) -> Tuple[float, float, List]:
    """Average loss, overall accuracy and per-class accuracy of a classifier."""
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    device = _resolve_device(gpu)
    model.to(device)
    model.eval()

    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    class_correct = defaultdict(int)
    class_total = defaultdict(int)

    with torch.no_grad():
        for inputs, labels in loader:
            inputs = inputs.to(device)
            labels = labels.to(device)
            outputs = model(inputs)

            loss = loss_fn(outputs, labels)
            num_samples_in_batch = inputs.size(0)
            total_loss += loss.item() * num_samples_in_batch

            _, predicted = torch.max(outputs.data, 1)
            total_correct += (predicted == labels).sum().item()
            total_samples += num_samples_in_batch

            # Tally per-class correctness on CPU.
            correct_preds = (predicted == labels).cpu()
            labels_cpu = labels.cpu()
            for i in range(len(labels_cpu)):
                label = labels_cpu[i].item()
                class_total[label] += 1
                if correct_preds[i]:
                    class_correct[label] += 1

    average_loss = total_loss / total_samples
    overall_accuracy = total_correct / total_samples

    if not class_total:
        return average_loss, overall_accuracy, np.array([])

    num_classes = max(class_total.keys()) + 1
    per_class_accuracy = np.zeros(num_classes)
    for c, total in class_total.items():
        if total > 0:
            per_class_accuracy[c] = class_correct[c] / total

    per_class_accuracy = np.round(1000 * per_class_accuracy) / 10  # scale to percentage

    return round(average_loss, 4), round(100 * overall_accuracy, 3), per_class_accuracy.tolist()


def evaluate_client(
    models: List[nn.Module],
    dataset: Dataset,
    assignment: torch.Tensor,
    gpu: Optional[torch.device],
    loss_fn: nn.Module,
    batch_size: int = 512
) -> Tuple[float, float]:
    """Specialization accuracy: model i is only scored on samples assigned to it."""
    if len(dataset) != len(assignment):
        raise ValueError(
            f"Dataset length ({len(dataset)}) does not match assignment length ({len(assignment)})."
        )

    device = _resolve_device(gpu)

    total_correct = 0
    total_loss = 0.0
    total_samples_processed = 0

    for i, model in enumerate(models):
        indices = (assignment == i).nonzero(as_tuple=False).squeeze(-1)
        if len(indices) == 0:
            continue

        subset = Subset(dataset, indices.tolist())
        loader = DataLoader(subset, batch_size=batch_size, shuffle=False)

        total_samples_processed += len(subset)

        model.to(device)
        model.eval()

        with torch.no_grad():
            for inputs, labels in loader:
                inputs = inputs.to(device)
                labels = labels.to(device)
                outputs = model(inputs)

                loss = loss_fn(outputs, labels)
                total_loss += loss.item() * inputs.size(0)

                _, predicted = torch.max(outputs.data, 1)
                total_correct += (predicted == labels).sum().item()

    if total_samples_processed == 0:
        print("Warning: no samples were assigned to any of the provided models.")
        return 0.0, 0.0

    overall_accuracy = total_correct / total_samples_processed
    average_loss = total_loss / total_samples_processed

    return round(100 * overall_accuracy, 1), round(average_loss, 4)
