"""Audit the archived confusion matrix or score a new set of predictions."""
import json


def summarize(tn, fp, fn, tp):
    if any(type(n) is not int or n < 0 for n in (tn, fp, fn, tp)):
        raise ValueError("Counts must be nonnegative integers")
    if not (tn + fp and fn + tp):
        raise ValueError("Both classes must occur in the evaluation set")
    recall = tp / (tp + fn)
    specificity = tn / (tn + fp)
    total = tn + fp + fn + tp
    return {
        "matrix": [[tn, fp], [fn, tp]],
        "accuracy": (tn + tp) / total,
        "majority_baseline": max(tn + fp, fn + tp) / total,
        "balanced_accuracy": (recall + specificity) / 2,
        "class_1_precision": tp / (tp + fp) if tp + fp else None,
        "class_1_recall": recall,
        "class_1_f1": 2 * tp / (2 * tp + fp + fn),
        "class_0_recall": specificity,
    }


if __name__ == "__main__":
    # Transcribed from the saved heatmap in ML_Oil_Spill.ipynb.
    print(json.dumps(summarize(225, 0, 10, 0), indent=2))
