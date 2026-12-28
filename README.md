# RAISE

**Resource-Adaptive Intelligent Selection of Experts for Federated Mixture-of-Experts Training**

RAISE is a federated mixture-of-experts (FedMoE) framework that adapts expert selection to each client's resources and local data. Before training starts in each round, a client decides **how many global experts to download** and **which ones to train**.

Why make both decisions up front? A device with limited memory or bandwidth may slow down an entire round if it has to train as many experts as a more capable device. And if every client downloads the same two experts, the rest of the pool receives no updates, even when local routing is perfectly balanced.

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

## Results

We compared RAISE with eight federated learning methods on MNIST, Fashion-MNIST, CIFAR-10, and CIFAR-100 at two levels of data heterogeneity. RAISE ranked first in mean Top-1 accuracy in five of the eight settings and second in the other three.

The table compares RAISE with the highest-scoring alternative at each level of data heterogeneity (α). Each value is the mean Top-1 test accuracy over the final three communication rounds.

| Dataset | α | RAISE | Best competing method |
| :--- | :---: | ---: | ---: |
| CIFAR-10 | 0.5 | **64.27%** | 63.55% (SCAFFOLD) |
| CIFAR-10 | 1.0 | **82.47%** | 78.55% (PM-MOE) |
| CIFAR-100 | 0.5 | **37.14%** | 36.74% (FedMoE-DA) |
| CIFAR-100 | 1.0 | 58.25% | **58.29%** (SCAFFOLD) |
