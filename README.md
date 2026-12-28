# RAISE

**Resource-Adaptive Intelligent Selection of Experts for Federated Mixture-of-Experts Training**

RAISE is a federated mixture-of-experts (FedMoE) framework that adapts expert selection to each client's resources and local data. Before training starts in each round, a client decides **how many global experts to download** and **which ones to train**.

Why make both decisions up front? A device with limited memory or bandwidth may slow down an entire round if it has to train as many experts as a more capable device. And if every client downloads the same two experts, the rest of the pool receives no updates, even when local routing is perfectly balanced.

[Quick start](#try-it-offline) · [Algorithm and equations](docs/METHOD.md) · [Configuration](docs/SETTINGS.md) · [Ablations](#ablations)

## How RAISE works

1. **Set an expert budget.** Each client uses its computing capacity, available memory, and bandwidth to determine the number of global experts it will train.
2. **Select experts.** The client scores eligible experts on its local data. A popularity penalty favors less frequently selected experts when their local scores are close. The server computes popularity from cumulative client requests across rounds.
3. **Train and aggregate.** Each client downloads its selected experts and keeps that set fixed for the round. A local gate combines their predictions with a private expert's prediction for each input. The server aggregates updates separately for each global expert, weighting them by the contributing clients' dataset sizes.

### Example round

Three clients share a pool of four global experts. Their budgets determine how many experts they can download, while their rankings determine which experts they choose.

| Client | Expert budget | Global experts downloaded |
| :--- | :---: | :--- |
| C1 | 3 | E1, E3, E4 |
| C2 | 2 | E2, E4 |
| C3 | 1 | E2 |

Here, E2 receives updates from C2 and C3. E3 receives an update only from C1. Each client's private expert stays on its device.

## Results reported in the paper

We compared RAISE with eight federated learning methods on MNIST, Fashion-MNIST, CIFAR-10, and CIFAR-100 at two levels of data heterogeneity. RAISE ranked first in mean Top-1 accuracy in five of the eight settings and second in the other three.

The table compares RAISE with the highest-scoring alternative at each level of data heterogeneity (α). Each value is the mean Top-1 test accuracy over the final three communication rounds.

| Dataset | α | RAISE | Best competing method |
| :--- | :---: | ---: | ---: |
| CIFAR-10 | 0.5 | **64.27%** | 63.55% (SCAFFOLD) |
| CIFAR-10 | 1.0 | **82.47%** | 78.55% (PM-MOE) |
| CIFAR-100 | 0.5 | **37.14%** | 36.74% (FedMoE-DA) |
| CIFAR-100 | 1.0 | 58.25% | **58.29%** (SCAFFOLD) |

This repository provides a single-process PyTorch reference implementation of RAISE. The results above come from the paper. The offline example below checks the training protocol on generated inputs.

## Try it offline

From the project root, use Python 3.9 or newer with matching PyTorch and torchvision packages. The CPU checks used Python 3.13, PyTorch 2.9.1 and torchvision 0.24.1. The manuscript reports a different training environment. For a GPU installation, install a compatible CUDA build of PyTorch and torchvision in the virtual environment before installing the remaining requirements.

**Windows PowerShell**

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe main.py
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

**Linux or macOS** — use a matching wheel pair for the platform.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python main.py
python -m unittest discover -s tests -v
```

With no arguments, `main.py` runs three CPU rounds on a tiny generated image fixture. It needs no external data or model weights. The first round allocates **3, 2 and 1 global experts** to clients 0, 1 and 2. The resulting six assignments count independently of upload success. The toy configuration checks the implementation and has no benchmark interpretation.

The commands below assume that `python` refers to this environment. On Windows you can continue to use `.\.venv\Scripts\python.exe` directly.

## Run RAISE

Check a configuration and its first-round budgets without loading data or weights.

```sh
python main.py --config configs/cifar10.yaml --set alpha=0.5 --check
```

Each dataset configuration accepts `alpha=0.5` and `alpha=1.0`. The default is 1.0. These examples start training, so review the [provisional settings](configs/reference.yaml) first.

```sh
python main.py --config configs/mnist.yaml --download
python main.py --config configs/fashion_mnist.yaml --download
python main.py --config configs/cifar10.yaml --set alpha=0.5 --download
python main.py --config configs/cifar100.yaml --set alpha=1.0 --download
```

The download flag permits torchvision to obtain the dataset. Pretrained backbones can separately fetch ImageNet weights if the torch cache is empty. For an offline benchmark, provide both caches in advance. The `--device` option accepts `auto`, `cpu` or `cuda`. The simulator keeps inactive clients on CPU.

Configuration order is [paper settings](configs/default.yaml), [reference choices](configs/reference.yaml), dataset YAML, then command-line overrides. The benchmark presets use ten clients, 200 communication rounds, ten default local epochs, a batch size of 128, SGD with learning rate 0.05 and weight decay 0.0001. Use a resource trace to specify different local epoch counts. The [configuration notes](docs/SETTINGS.md) distinguish settings reported in the paper from choices made for this implementation.

### Participation and failures

```sh
python main.py --set trace=configs/example_trace.json metadata=configs/example_metadata.json
```

This offline example changes participants and resources, gives one client an extra epoch and drops one upload. The requested experts still receive assignment counts. Only returned updates contribute to model aggregation. If no profile class qualifies for another round, the simulator saves the state and stops.

For a new partition, set `partition=iid` or `partition=dirichlet`. To reuse an exact split, pass `--set partition_file=path/to/partition.json`. See [input formats](docs/METHOD.md#inputs) for the JSON schemas.

### Outputs and resuming

```sh
python main.py --output runs/example
python main.py --config runs/example/config.json --resume runs/example/latest.pt --evaluate-only
python main.py --set rounds=5 --resume runs/example/latest.pt --output runs/continued
```

Choose a new output directory each time. Otherwise a timestamped directory is created under `runs/`. Evaluation alone prints the saved model's metrics without training or writing another run. For a non-default configuration, repeat its config and overrides when resuming. Only load trusted local checkpoints. The simulator checks the model and training settings, past schedule and partition indices before continuing.

| File | Contents |
| --- | --- |
| `config.json` and `environment.json` | Resolved settings, device, PyTorch version and split digest |
| `partition.json` and `schedule.json` | Exact example indices and resolved round plans |
| `history.jsonl` | Budgets, requests, contributors, counts, client steps, transfer counts and evaluation per round |
| `summary.json` | Mean and population standard deviation of final-three-round Top-1, first sampled loss below the target |
| `latest.pt` | Shared backbone, server pool, metadata, counters, optional reference gate, client states and history |

Accuracy and F1 are fractions. The reported loss threshold uses recorded checkpoints, every 20 rounds in benchmark presets. Communication volume covers global head values only. Single-process elapsed time does not measure parallel round latency. Checkpoints include private client state for local simulation and should stay private.

### Ablations

The commands below print the training commands for the seven local-weight settings in Figure 8 and the three backbones in Figure 9. Append `--run` to execute. Both allocation and popularity-aware selection stay enabled.

```sh
python scripts/ablation.py beta --dataset cifar10 --alpha 1.0
python scripts/ablation.py backbone --dataset cifar10 --alpha 1.0
```

The standard local weight is `beta=1`. Zero removes the local prediction. Use `lambda_s=1` for affinity-only ranking. The two parameters affect different stages of a round.
