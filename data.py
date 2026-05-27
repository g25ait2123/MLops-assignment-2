"""
data.py — Data loading, sampling, train/test split, and encoding.

Loads the Goodreads book genre classification dataset,
samples reviews per genre, splits into train/test, tokenizes,
and saves processed datasets to disk.
"""

import os
import json
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from transformers import DistilBertTokenizerFast
from datasets import load_dataset

from utils import GenreDataset


# Configuration
MODEL_NAME = "distilbert-base-cased"
MAX_LENGTH = 512
SAMPLES_PER_GENRE = 200
TEST_SIZE = 0.2
RANDOM_SEED = 42
DATA_DIR = "./data"


def load_goodreads_dataset():
    """
    Load the Goodreads book genre classification dataset from HF Datasets.

    Returns:
        tuple: (DataFrame with 'text' and 'label' columns, label2id dict, id2label dict)

    Raises:
        RuntimeError: If dataset fails to load
    """
    try:
        print("Loading Goodreads dataset from Hugging Face...")
        dataset = load_dataset("pszemraj/goodreads-bookgenres")

        # Get genre names from features
        genre_names = dataset["train"].features["Genres"].feature.names
        print(f"Found {len(genre_names)} genres: {genre_names}")

        # Convert to single-label by taking the first active genre
        records = []
        for split_name in ["train", "validation", "test"]:
            for item in dataset[split_name]:
                genres = item["Genres"]
                # Find the first active genre (value == 1)
                active_genres = [i for i, g in enumerate(genres) if g == 1]
                if active_genres:
                    primary_genre = active_genres[0]
                    records.append({
                        "text": item["Description"],
                        "label": genre_names[primary_genre],
                    })

        df = pd.DataFrame(records)

        # Create label mappings from actual genres in data
        unique_labels = sorted(df["label"].unique())
        label2id = {label: idx for idx, label in enumerate(unique_labels)}
        id2label = {idx: label for label, idx in label2id.items()}

        print(f"Dataset loaded successfully. Total samples: {len(df)}")
        print(f"Genres ({len(unique_labels)}): {unique_labels}")
        return df, label2id, id2label

    except Exception as e:
        raise RuntimeError(f"Failed to load Goodreads dataset: {e}")


def sample_data(df, n_per_genre=SAMPLES_PER_GENRE, seed=RANDOM_SEED):
    """
    Randomly sample up to n reviews per genre for manageable training.
    """
    sampled_dfs = []
    for label, group in df.groupby("label"):
        n = min(len(group), n_per_genre)
        sampled_dfs.append(group.sample(n=n, random_state=seed))
    sampled = pd.concat(sampled_dfs).reset_index(drop=True)
    print(f"Sampled {len(sampled)} total reviews ({n_per_genre} max per genre)")
    return sampled


def split_data(df, test_size=TEST_SIZE, seed=RANDOM_SEED):
    """
    Split data into training and test sets with stratification.
    """
    train_df, test_df = train_test_split(
        df, test_size=test_size, random_state=seed, stratify=df["label"]
    )
    print(f"Split: {len(train_df)} train, {len(test_df)} test")
    return train_df, test_df


def tokenize_data(texts, labels, tokenizer, max_length=MAX_LENGTH):
    """
    Tokenize text inputs and create a GenreDataset.
    """
    encodings = tokenizer(
        texts,
        truncation=True,
        padding=True,
        max_length=max_length,
        return_tensors=None,
    )
    return GenreDataset(encodings, labels)


def main():
    """Orchestrate the full data pipeline."""
    import torch

    # Create data directory
    os.makedirs(DATA_DIR, exist_ok=True)

    # Load tokenizer
    print(f"Loading tokenizer: {MODEL_NAME}")
    tokenizer = DistilBertTokenizerFast.from_pretrained(MODEL_NAME)

    # Load and prepare dataset
    df, label2id, id2label = load_goodreads_dataset()

    # Sample data
    df_sampled = sample_data(df)

    # Split into train/test
    train_df, test_df = split_data(df_sampled)

    # Encode labels as integers
    train_labels = [label2id[label] for label in train_df["label"]]
    test_labels = [label2id[label] for label in test_df["label"]]

    # Tokenize
    print("Tokenizing training data...")
    train_texts = train_df["text"].tolist()
    train_dataset = tokenize_data(train_texts, train_labels, tokenizer)

    print("Tokenizing test data...")
    test_texts = test_df["text"].tolist()
    test_dataset = tokenize_data(test_texts, test_labels, tokenizer)

    # Save datasets
    torch.save(train_dataset, os.path.join(DATA_DIR, "train_dataset.pt"))
    torch.save(test_dataset, os.path.join(DATA_DIR, "test_dataset.pt"))

    # Save metadata (including label mappings)
    num_labels = len(label2id)
    metadata = {
        "model_name": MODEL_NAME,
        "max_length": MAX_LENGTH,
        "samples_per_genre": SAMPLES_PER_GENRE,
        "train_size": len(train_dataset),
        "test_size": len(test_dataset),
        "num_labels": num_labels,
        "label2id": label2id,
        "id2label": {str(k): v for k, v in id2label.items()},
    }
    with open(os.path.join(DATA_DIR, "metadata.json"), "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"\nData pipeline complete!")
    print(f"  Num labels: {num_labels}")
    print(f"  Train samples: {len(train_dataset)}")
    print(f"  Test samples: {len(test_dataset)}")
    print(f"  Saved to: {DATA_DIR}/")


if __name__ == "__main__":
    main()
