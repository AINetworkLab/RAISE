"""Pooled classification metrics and round-level summaries for Section VI-A."""

from math import fsum, isfinite
from statistics import mean, pstdev


class ClassificationMetrics:
    """Accumulate single-label test predictions across clients and mini-batches."""

    def __init__(self, num_classes: int):
        if type(num_classes) is not int or num_classes < 1:
            raise ValueError("num_classes must be a positive integer")
        self.num_classes = num_classes
        self._support = [0] * num_classes
        self._predicted = [0] * num_classes
        self._correct = [0] * num_classes
        self._loss_sum = 0.0

    def update(self, targets: list[int], predictions: list[int], loss_sum: float) -> None:
        """Add one batch. Pass the sum of its per-example losses, not the mean."""
        if len(targets) != len(predictions):
            raise ValueError("Each target needs one prediction")
        if not isfinite(loss_sum):
            raise ValueError("loss_sum must be finite")
        if any(
            type(label) is not int or not 0 <= label < self.num_classes
            for labels in (targets, predictions)
            for label in labels
        ):
            raise ValueError("Class IDs must be integers in [0, num_classes)")
        for target, prediction in zip(targets, predictions):
            self._support[target] += 1
            self._predicted[prediction] += 1
            if target == prediction:
                self._correct[target] += 1
        self._loss_sum += loss_sum

    def compute(self) -> dict:
        """Return metrics as fractions. Absent classes contribute zero to macro F1."""
        samples = sum(self._support)
        if samples == 0:
            raise ValueError("Cannot evaluate an empty set")
        accuracy = sum(self._correct) / samples
        # 2 TP + FP + FN is the total number of predicted and actual positives.
        f1 = [
            2 * tp / (actual + pred) if actual + pred else 0.0
            for tp, actual, pred in zip(self._correct, self._support, self._predicted)
        ]
        return {
            "samples": samples,
            "accuracy": accuracy,
            "loss": self._loss_sum / samples,
            "macro_f1": fsum(f1) / self.num_classes,
            "micro_f1": accuracy,  # One prediction and one target for each example.
            "weighted_f1": fsum(n * score for n, score in zip(self._support, f1)) / samples,
        }


def summarize(history: list[dict], threshold: float) -> dict:
    """Summarize the final three rounds and first recorded loss strictly below target."""
    rounds = sorted(history, key=lambda row: row["round"])
    last = [row["accuracy"] for row in rounds[-3:]]
    first = next(
        (
            row["round"]
            for row in rounds
            if row["checkpoint_loss"] is not None and row["checkpoint_loss"] < threshold
        ),
        None,
    )
    return {
        "mean_top1_last_3": mean(last) if len(last) == 3 else None,
        "std_top1_last_3": pstdev(last) if len(last) == 3 else None,
        "first_loss_below": first,
    }
