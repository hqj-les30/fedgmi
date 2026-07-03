# FedGMI

[![arXiv](https://img.shields.io/badge/arXiv-2605.08760-b31b1b.svg)](https://arxiv.org/abs/2605.08760)

**FedGMI** 的官方 PyTorch 实现。完整方法与分析请参阅论文。

> **FedGMI: Generative Model-Driven Federated Learning for Probabilistic Mixture Inference**
> Qijun Hou, Yuchen Shi, Pingyi Fan, Khaled B. Letaief — [arXiv:2605.08760](https://arxiv.org/abs/2605.08760)

[English](README.md) | [中文](README_zh.md)

---

## 仓库结构

```
fedgmi/
├── main.py                  # 入口：参数解析与实验启动
├── servers.py               # GMIServer：编排流程 + 聚合
├── clients.py               # GMIClient：本地学习、混合估计、成分更新
├── clients_preparation.py   # 按数据集构建合成的混合场景
├── cluster_initializer.py   # 跨模型距离 + 贪心簇初始化
├── models.py                # 生成（VAE）与目标（分类器）模型 + 损失
├── evaluation.py            # 准确率 / 重构指标、绘图、样本网格
├── utils.py                 # 日志、设备解析、多进程辅助函数
├── bbmodels/                # VAE 主干结构
│   ├── vaemodels.py         #   MLP 条件 VAE（MNIST）
│   ├── lettersvaemodel.py   #   卷积 VAE（EMNIST）
│   └── cifarvaemodel.py     #   卷积 VAE（CIFAR-10）
└── datawrappers/            # 数据集封装 + 采样器（干净与旋转变体）
    ├── mnist.py / mnist_rotation.py
    ├── cifar.py / cifar_rotation.py
    └── letters_lower.py / letters_upper.py
```

---

## 安装

### 依赖

- Python ≥ 3.9
- PyTorch（含 CUDA）+ torchvision
- NumPy、Matplotlib

安装依赖：

```bash
pip install -r requirements.txt
```

> 首次运行时，程序会通过 torchvision 将 MNIST / EMNIST / CIFAR-10 下载到 `./data/`，并在其中缓存按类别均衡的索引文件。

---

## 数据集与混合场景

每个客户端的数据是若干成分的混合。成分数量由 `-m`（`--n-clusters`）指定。

| 数据集   | `-m` | 成分                          | 类别数 |
|----------|------|-------------------------------|--------|
| EMNIST   | 2    | 小写字母 vs. 大写字母          | 26     |
| MNIST    | 2    | 干净数字 vs. 旋转 90° 数字      | 10     |
| MNIST    | 3    | 0° / 90° / 180° 旋转           | 10     |
| CIFAR-10 | 2    | 干净图像 vs. 旋转 90° 图像      | 10     |
| CIFAR-10 | 3    | 0° / 90° / 180° 旋转           | 10     |

每个客户端的混合比例由 `--mix-mode` 控制：

- `linear` —— 比例在客户端之间线性递增（有序异质）
- `random` —— 每个客户端的比例均匀随机抽取

---

## 使用方法

### 快速开始

在 MNIST（干净数字 vs. 旋转 90° 数字）、30 个客户端、2 个成分、4 张 GPU 上运行：

```bash
python main.py -d MNIST -m 2 -n 30 -x random -t 12 -l 40 -s 5 -g 0,1,2,3
```

单卡运行：

```bash
python main.py -d MNIST -m 2 -n 30 -g 0
```

### 命令行参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `-d, --dataset` | `MNIST` | 数据集：`MNIST` / `EMNIST` / `cifar10` |
| `-x, --mix-mode` | `random` | 混合比例模式：`linear` / `random` |
| `-n, --n-clients` | `30` | 客户端数量 |
| `-m, --n-clusters` | `2` | 混合成分数量 |
| `-g, --gpu-ids` | `0,1,2,3` | 逗号分隔的 GPU 编号（多卡进程池） |
| `-i, --info` | — | 追加到结果目录名的额外标记 |
| `-p, --path` | `./result/` | 结果根目录 |
| `-l, --local-epochs` | `40` | 本地学习轮数 |
| `-b, --batch-size` | `256` | 批大小 |
| `-t, --total-epochs` | `12` | 全局通信轮数 |
| `-w, --warm-up` | `20` | 生成模型预热轮数 |
| `-s, --selection-size` | `5` | 每轮选中的客户端数 |
| `--skip-local-training` | 关闭 | 跳过本地学习并加载已保存的检查点 |
| `--skip-result-process` | 关闭 | 跳过结果处理 |

> 当 GPU 多于一张时，FedGMI 会创建进程池（每张 GPU 一个 worker）并将每个 worker 绑定到对应设备。

### 输出

结果保存在 `result/<实验名>/` 下：

```
result/FedGMI_MNIST_random_n30_m2_l40_s5_t12_w20/
├── log.log                 # 完整运行日志
├── details.jsonl           # 每个评估轮次一条 JSON 记录
└── init_gen_models.pth     # 初始化的各成分生成模型
```

---

## 引用

如果本工作对你有帮助，请引用我们的论文：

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

## 许可证

本项目基于 [MIT 许可证](LICENSE) 发布。
