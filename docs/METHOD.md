# Reading the implementation against the paper

The simulator uses zero-based client and expert IDs. Trace and output rounds start at 1, so round 1 corresponds to $t=0$ in Algorithm 1. Stable expert IDs index the output columns of every gate.

## A communication round

1. `Trainer.step` resolves the participants and calls `Registry.prepare`. Participants share the same resource maxima, score range, eligible set and pre-round popularity vector.
2. `Client.request` evaluates the gate once across the client's full training set. Requests are fixed before any client trains. No request can change another client's ranking within that round.
3. `Server.download` copies the requested classifier heads. `Client.train` updates the selected heads, the gate and the private expert over the local mini-batches. The simulator holds a single frozen feature extractor.
4. `Server.aggregate` applies each returned head delta with its own contributor denominator. The server receives no private head. Optional copies of uploaded gates form a separate reference.
5. `Registry.finish` accounts for all requests and recomputes eligibility. The server exposes only eligible profiles and shares at the next preparation step. The offline log records full counts and contributors for analysis.

### Equation map

| Paper | Implementation | Check |
| --- | --- | --- |
| (1) | [reference_objective](../algorithms/diagnostics.py) evaluates the fixed reference expectation from supplied client weights, subset probabilities and regularized losses | [Reference tests](../tests/test_diagnostics.py) |
| (2)–(3), VI-D | [mix_predictions](../models/moe.py) and [predict](../federated/client.py) combine the fixed subset with one private head | [Gate and mixture tests](../tests/test_models.py) |
| (4)–(7) | [allocate](../algorithms/allocation.py) normalizes resources over participants and applies the affine map, floor and pool cap | [Budget boundaries](../tests/test_algorithms.py) |
| (8)–(9) | [Gate](../models/gating.py) emits $M$ raw logits. [mean_affinity](../federated/client.py) sums over examples before dividing by the sample count | [Short final batch](../tests/test_training.py) |
| (10)–(13) | [selection](../algorithms/selection.py) uses prior counts over all $M$ experts and ranks eligible IDs by Eq. (11) | [Ranking and subset bounds](../tests/test_algorithms.py) |
| (14)–(17), (44) | [Client.train](../federated/client.py) computes all gradients at the same parameter state and takes one optimizer step per batch | [Independent regularized SGD calculation](../tests/test_training.py) |
| (18), (47)–(48) | [aggregate_deltas](../algorithms/aggregation.py) adds the sample-weighted mean delta of successful contributors to each expert | [Contributor sets and weights](../tests/test_aggregation.py) |
| (19) | [Registry](../federated/protocol.py) and [eligible_experts](../algorithms/anonymity.py) union distinct contributors by class | [Eligibility and re-entry](../tests/test_protocol.py) |
| (20)–(28) | [latency_comparison](../algorithms/diagnostics.py) compares modeled latency and the fixed-total integer optimum | [Exhaustive enumeration](../tests/test_diagnostics.py) |
| (31)–(32), (42)–(43) | [assignment_dynamics and concentration_comparison](../algorithms/diagnostics.py) compute selection-share changes and compare rankings | [History and overlap tests](../tests/test_diagnostics.py) |

Algorithm 1 directly selects the highest-scoring eligible experts. The fixed distribution in Eq. (1), the deadline characterization in Lemma 1 and the bounds in Section V are analytical tools. They introduce no random subset sampling step, latency optimizer or inverse-probability correction in training.

### Important distinctions

- **Budget.** For each resource dimension, only participating clients enter the maximum. Equal capability scores give the lower budget before the pool cap. Decimal resource inputs use rational arithmetic through the floor to avoid losing an expert at an integer boundary.
- **Ranking.** The score is $\lambda_s\bar{s}_{i,m}-(1-\lambda_s)P_m$. This form also works at $\lambda_s=0$. When positive, $\lambda_s$ allows the equivalent normalization in Eq. (12). Exact ties use the lower ID. The popularity term never enters the per-input softmax.
- **Training.** Global columns retain the exact order of the downloaded heads. The local expert contributes $\beta e^0$ to the softmax denominator. The implementation uses $\log\beta$ for positive values, omits the private prediction at zero and supports a private-only round when $k_i=0$ and $\beta>0$. An empty eligible pool still prevents the start of a round.
- **Aggregation.** Each request counts once per expert. Training steps depend on the dataset size and local epochs. Only successful uploads count toward the aggregation denominator and the anonymity threshold. An expert with no contributors keeps its parameters.
- **Coverage.** The full assignment history remains intact when an expert becomes ineligible. If the refreshed profile of a withheld expert joins a class with sufficient distinct contributors, it becomes eligible again. The default metadata puts identical heads together. Varying membership requires external profile updates.

## Inputs

All override paths are relative to the working directory unless absolute. Each configuration key is flat. CLI overrides accept JSON numbers, arrays, booleans and `null`, as well as plain strings.

| Key | Input |
| --- | --- |
| `resources` | One nonnegative triple per client in the order compute, bandwidth and memory. Units must agree across clients for each dimension. |
| `participants` | Number of clients sampled uniformly without replacement each round. Null includes everyone. |
| `trace` | [JSON object](../configs/example_trace.json) keyed by one-based round. Unspecified rounds use the base settings. |
| `metadata` | [Initial JSON object](../configs/example_metadata.json) with optional `profiles` and `eligible`. Release entire equivalence classes. |
| `partition_file` | JSON object with `train` and `test` objects, each mapping every client ID to a nonempty list of indices in its own official split. Each split must be covered exactly once. |

A trace entry can supply a `participants` list, per-client `resources`, `epochs` and `delays` maps, a list of `failed` uploads and a complete `profiles_after` array. Delays are seconds of simulated waiting. Resources, epochs, delays, failed IDs and participant overrides apply to that round only. The latest profiles persist until replaced. Each profile may specify a domain, positive size and public accuracy in [0, 1]. The default generalization groups public accuracy into deciles. No client test score is used to invent a public measurement.

Client partitioning is interchangeable. The provisional Dirichlet procedure draws one vector per class and reuses proportions across training and testing. Largest-remainder rounding preserves the number of examples. Empty clients receive one item from the largest split. Supplying `partition_file` bypasses sampling.

## Metrics and state

After aggregation the offline evaluator uses each previously trained client's most recent selected IDs with the current global weights, its local gate and its private expert. Evaluation neither changes eligibility nor adds any requests. The simulator pools predictions across the corresponding client test splits. These conventions are documented in the [configuration notes](SETTINGS.md).

The history records the unregularized training cross entropy averaged over examples seen, alongside the number of steps. SGD applies the specified weight decay to active parameters. Its mini-batches use seeded shuffling without replacement within each epoch. The conditional sampling and smoothness assumptions in Section V are theoretical assumptions.

The `round_counts` and `assignment_counts` vectors give current and cumulative requests. `selection_shares`, `share_change` and `concentration` refer to the full expert pool after the round. `broadcast_shares` contains only the information released before it. Head transfer values exclude the backbone, any optional gate, metadata and offline evaluation.

The checkpoint contains the full simulation, including private state. Each round has its own per-client data shuffle seed. Standard SGD here has no momentum. Restore at a round boundary with the same dataset and indices. The initial metadata is already captured in the checkpoint. Retain the trace if it affected previous participation or resources.

The diagnostic functions accept explicit inputs. For `latency_comparison`, supply measured or independently justified per-client coefficients and use the feasible limits in Section V-A. For `concentration_comparison`, use identical histories, participants, eligible pools and budgets for both rankings. A positive delta means lower concentration under popularity-aware ranking. The history term and same-round overlap can have opposite effects.
