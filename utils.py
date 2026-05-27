"""
utils.py — Shared helpers for the MLOps pipeline.

Contains label mappings, custom PyTorch Dataset class, and compute_metrics function.
"""

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score


# Genre label mappings (UCSD Goodreads book genres — 18 classes)
LABEL2ID = {
    "Arts & Design": 0,
    "Business & Finance": 1,
    "Children & Young Adult": 2,
    "Countries & Geography": 3,
    "Food & Cooking": 4,
    "Health & Medicine": 5,
    "History & Politics": 6,
    "Literature & Fiction": 7,
    "Mystery & Thriller": 8,
    "Nature & Environment": 9,
    "Non-Fiction": 10,
    "Other": 11,
    "Philosophy & Religion": 12,
    "Romance": 13,
    "Science & Technology": 14,
    "Science Fiction & Fantasy": 15,
    "Self-Help & Wellness": 16,
    "Sports & Recreation": 17,
}

ID2LABEL = {v: k for k, v in LABEL2ID.items()}
NUM_LABELS = len(LABEL2ID)


class GenreDataset(torch.utils.data.Dataset):
    """
    Custom PyTorch Dataset wrapping tokenized encodings and labels.

    Each item returns a dict with:
    - input_ids: torch.Tensor[int]
    - attention_mask: torch.Tensor[int]
    - labels: torch.Tensor[int]
    """

    def __init__(self, encodings, labels):
        """
        Args:
            encodings: Tokenizer output dict with 'input_ids' and 'attention_mask'
            labels: List of integer labels
        """
        self.encodings = encodings
        self.labels = labels

    def __getitem__(self, idx):
        item = {key: torch.tensor(val[idx]) for key, val in self.encodings.items()}
        item["labels"] = torch.tensor(self.labels[idx])
        return item

    def __len__(self):
        return len(self.labels)


def compute_metrics(eval_pred):
    """
    Compute accuracy and weighted F1 score from model predictions.

    Args:
        eval_pred: EvalPrediction object with .predictions and .label_ids

    Returns:
        dict with 'accuracy' and 'f1' keys
    """
    predictions, labels = eval_pred
    preds = np.argmax(predictions, axis=1)
    return {
        "accuracy": accuracy_score(labels, preds),
        "f1": f1_score(labels, preds, average="weighted"),
    }
