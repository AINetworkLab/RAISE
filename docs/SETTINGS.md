# Configuration notes

The training presets combine three layers of settings. Command-line overrides take precedence. Each run saves its resolved configuration, partition, participation schedule and random seed so that it can be repeated.

| File | Purpose |
| --- | --- |
| [default.yaml](../configs/default.yaml) | Shared settings from Sections IV and VI |
| [reference.yaml](../configs/reference.yaml) | Explicit choices for details left open in the paper |
| Dataset YAML or [smoke.yaml](../configs/smoke.yaml) | Data source and scenario-specific overrides |

## Benchmark settings

The four benchmark presets use 10 clients, 200 communication rounds, SGD with a learning rate of 0.05, weight decay of 0.0001 and a batch size of 128. The default schedule uses ten local epochs per round. A trace can set different epoch counts per client and round. The standard backbone is an ImageNet-pretrained ResNet-18. The standard local weight is 1.

Use a dataset configuration with either 0.5 or 1.0 for the heterogeneity parameter. The following command checks the first-round budgets without downloading data or running training.

~~~sh
python main.py --config configs/cifar10.yaml --set alpha=0.5 --check
~~~

## Reference choices

The following defaults make the simulator runnable. Their precise values, partition indices and resource traces can affect results. Use the original run inputs when comparing against a particular experiment.

| Setting | Reference value | Meaning |
| --- | --- | --- |
| experts | 10 | Global heads in the server pool |
| k_min, k_max | 1, 4 | Resource-based limits before the eligible-pool cap |
| omega | Equal thirds | Compute, bandwidth and memory weights, in that order |
| epsilon | 1e-8 | Denominator floor for the capability range |
| lambda_s | 0.5 | Weight on local affinity in the ranking score |
| anonymity_k | 2 | Distinct successful contributors needed per generalized class |
| gate_channels, gate_hidden | [16, 32], 64 | Convolutional channels and hidden linear width |
| eta_gate, eta_local, eta_expert | null | Each block inherits the shared SGD learning rate |
| participants | null | All clients participate unless a trace overrides the schedule |
| aggregate_gate, reference_after | false, null | Clients keep their own gates. No reference is applied by default. |
| partition, seed | dirichlet, 42 | Class-wise client proportions and the simulation seed |

## Model and simulation conventions

- The gate sees native-sized images. Both convolutional layers use a 3 by 3 kernel, stride 2 and padding 1. ReLU follows each convolution and the first linear layer. The gate produces one raw logit per global head. Ties in subset ranking use the smaller expert ID.
- The feature extractor stays frozen, including BatchNorm statistics. Its inputs use three channels, bilinear resizing to 64 by 64 and ImageNet normalization. Each bias-free head maps the shared feature vector to class logits. The training loss applies cross entropy after mixing the logits. SGD uses no momentum.
- With no external trace, client i has an illustrative resource vector with all three components equal to i + 1. No delays or failed uploads are injected. The [example trace](../configs/example_trace.json) demonstrates the input format for the three-client offline case.
- The initial pool contains every expert unless metadata specifies otherwise. The example generalization map groups by domain, size and optional public accuracy decile. Equal heads with identical tags and no accuracy data form one class. A profile refresh can change these groups.
- If reference gate aggregation is enabled, returned gate copies are averaged by dataset size. An optional absence threshold controls when a new or returning client loads the reference.
- Evaluation pools the held-out predictions of clients that have trained at least once. Each uses its last selected IDs with the current global heads and its personal gate and head. The simulator logs macro, micro and weighted F1. Macro F1 includes every class, using zero for absent classes with no predictions.
- The Top-1 summary uses the mean and population standard deviation of the last three rounds. The loss target is checked strictly below 1.0 at 20-round intervals in the benchmark presets. Head transfer counts and modeled latency are separate from elapsed time on a single device.

See the [method map](METHOD.md) for equations, client indexing, input formats and checkpoint behavior.
