# FedGMI

[![arXiv](https://img.shields.io/badge/arXiv-2605.08760-b31b1b.svg)](https://arxiv.org/abs/2605.08760)

Official PyTorch implementation of **FedGMI**. For the full method and analysis, please refer to our paper.

> **FedGMI: Generative Model-Driven Federated Learning for Probabilistic Mixture Inference**
> Qijun Hou, Yuchen Shi, Pingyi Fan, Khaled B. Letaief — [arXiv:2605.08760](https://arxiv.org/abs/2605.08760)

[English](README.md) | [中文](README_zh.md)

---

## Repository structure

```
fedgmi/
├── main.py                  # Entry point: argument parsing and experiment launcher
├── servers.py               # GMIServer: orchestrates the pipeline + aggregation
├── clients.py               # GMIClient: local learning, mixture estimation, component updates
├── clients_preparation.py   # Builds the synthetic mixture scenarios per dataset
├── cluster_initializer.py   # Cross-model distance + greedy cluster seeding
├── models.py                # Generative (VAE) and target (classifier) models + losses
├── evaluation.py            # Accuracy / reconstruction metrics, plots, sample grids
├── utils.py                 # Logging, device parsing, multiprocess helpers
├── bbmodels/                # Backbone VAE architectures
│   ├── vaemodels.py         #   MLP conditional VAE (MNIST)
│   ├── lettersvaemodel.py   #   Convolutional VAE (EMNIST)
│   └── cifarvaemodel.py     #   Convolutional VAE (CIFAR-10)
└── datawrappers/            # Dataset wrappers + samplers (clean & rotated variants)
    ├── mnist.py / mnist_rotation.py
    ├── cifar.py / cifar_rotation.py
    └── letters_lower.py / letters_upper.py
```

---

## Installation

### Requirements

- Python ≥ 3.9
- PyTorch (with CUDA) + torchvision
- NumPy, Matplotlib

Install dependencies:

```bash
pip install -r requirements.txt
```

> The first run downloads MNIST / EMNIST / CIFAR-10 into `./data/` (via torchvision) and caches balanced per-class index files there.

---

## Datasets and mixture scenarios

Each client's data is a blend of components. The number of components is `m` (`--n-clusters`).

| Dataset  | `-m` | Components                              | Classes |
|----------|------|----------------------------------------|---------|
| EMNIST   | 2    | lowercase letters vs. uppercase letters | 26      |
| MNIST    | 2    | clean digits vs. 90°-rotated digits     | 10      |
| MNIST    | 3    | 0° / 90° / 180° rotations               | 10      |
| CIFAR-10 | 2    | clean images vs. 90°-rotated images     | 10      |
| CIFAR-10 | 3    | 0° / 90° / 180° rotations               | 10      |

The blend ratio per client is controlled by `--mix-mode`:

- `linear` — ratio increases linearly across clients (ordered heterogeneity)
- `random` — ratio drawn uniformly at random per client

---

## Usage

### Quick start

Run on MNIST (clean vs. 90°-rotated digits), 30 clients, 2 components, across 4 GPUs:

```bash
python main.py -d MNIST -m 2 -n 30 -x random -t 12 -l 40 -s 5 -g 0,1,2,3
```

Single-GPU run:

```bash
python main.py -d MNIST -m 2 -n 30 -g 0
```

### Command-line arguments

| Flag | Default | Description |
|------|---------|-------------|
| `-d, --dataset` | `MNIST` | Dataset: `MNIST` / `EMNIST` / `cifar10` |
| `-x, --mix-mode` | `random` | Mixture ratio mode: `linear` / `random` |
| `-n, --n-clients` | `30` | Number of clients |
| `-m, --n-clusters` | `2` | Number of mixture components |
| `-g, --gpu-ids` | `0,1,2,3` | Comma-separated GPU ids (multi-GPU pool) |
| `-i, --info` | — | Extra tag appended to the result directory name |
| `-p, --path` | `./result/` | Root directory for results |
| `-l, --local-epochs` | `40` | Local learning epochs |
| `-b, --batch-size` | `256` | Batch size |
| `-t, --total-epochs` | `12` | Number of global communication rounds |
| `-w, --warm-up` | `20` | Generative warm-up epochs |
| `-s, --selection-size` | `5` | Clients selected per round |
| `--skip-local-training` | off | Skip local learning and load saved checkpoints |
| `--skip-result-process` | off | Skip result processing |

> With more than one GPU, FedGMI spawns a process pool (one worker per GPU) and pins each worker to a device.

### Outputs

Results are written under `result/<experiment-title>/`:

```
result/FedGMI_MNIST_random_n30_m2_l40_s5_t12_w20/
├── log.log                 # full run log
├── details.jsonl           # one JSON record per evaluated epoch
└── init_gen_models.pth     # initial component generative models
```

---

## Citation

If you find this work useful, please cite our paper:

```bibtex
@misc{hou2026fedgmigenerativemodeldrivenfederated,
      title={FedGMI: Generative Model-Driven Federated Learning for Probabilistic Mixture Inference}, 
      author={Qijun Hou and Yuchen Shi and Pingyi Fan and Khaled B. Letaief},
      year={2026},
      eprint={2605.08760},
      archivePrefix={arXiv},
      primaryClass={cs.LG},
      url={https://arxiv.org/abs/2605.08760}, 
}
```

---

## License

This project is released under the [MIT License](LICENSE).
