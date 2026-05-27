"""
data.py — Data loading, sampling, train/test split, and encoding.

Loads the UCSD Goodreads book genre classification dataset,
samples reviews per genre, splits into train/test, tokenizes,
and saves processed datasets to disk.
"""

import os
import json
import pandas as pd
from sklearn.model_selection import train_test_split
from transformers import DistilBertTokenizerFast
from datasets import load_dataset

from utils import LABEL2ID, ID2LABEL, NUM_LABELS, GenreDataset


# Configuration
MODEL_NAME = "distilbert-base-cased"
MAX_LENGTH = 512
SAMPLES_PER_GENRE = 200
TEST_SIZE = 0.2
RANDOM_SEED = 42
DATA_DIR = "./data"


def load_goodreads_dataset():
    """
    Load the UCSD Goodreads book genre classification dataset from HF Datasets.

    Returns:
        pandas DataFrame with 'review_text' and 'genre' columns

    Raises:
        RuntimeError: If dataset fails to load
    """
    try:
        print("Loading Goodreads dataset from Hugging Face...")
        dataset = load_dataset("ucsd-ait/goodreads_bookgenre")
        df = dataset["train"].to_pandas()
        print(f"Dataset loaded successfully. Total samples: {len(df)}")
        return df
    except Exception as e:
        raise RuntimeError(f"Failed to load Goodreads dataset: {e}")


def sample_data(df, n_per_genre=SAMPLES_PER_GENRE, seed=RANDOM_SEED):
    """
    Randomly sample up to n reviews per genre for manageable training.

    Args:
        df: DataFrame with 'genre' column
        n_per_genre: Maximum samples per genre (default: 200)
        seed: Random seed for reproducibility

    Returns:
        Sampled DataFrame
    """
    sampled = df.groupby("genre").apply(
        lambda x: x.sample(n=min(len(x), n_per_genre), random_state=seed)
    ).reset_index(drop=True)
    print(f"Sampled {len(sampled)} total reviews ({n_per_genre} max per genre)")
    return sampled


def split_data(df, test_size=TEST_SIZE, seed=RANDOM_SEED):
    """
    Split data into training and test sets with stratification.

    Args:
        df: DataFrame with 'genre' column
        test_size: Fraction for test set (default: 0.2)
        seed: Random seed

    Returns:
        Tuple of (train_df, test_df)
    """
    train_df, test_df = train_test_split(
        df, test_size=test_size, random_state=seed, stratify=df["genre"]
    )
    print(f"Split: {len(train_df)} train, {len(test_df)} test")
    return train_df, test_df


def encode_labels(df):
    """
    Encode genre labels as integer values using LABEL2ID mapping.

    Args:
        df: DataFrame with 'genre' column

    Returns:
        List of integer labels
    """
    return [LABEL2ID[genre] for genre in df["genre"]]


def tokenize_data(texts, labels, tokenizer, max_length=MAX_LENGTH):
    """
    Tokenize text inputs and create a GenreDataset.

    Args:
        texts: List of text strings
        labels: List of integer labels
        tokenizer: HuggingFace tokenizer
        max_length: Maximum token length (default: 512)

    Returns:
        GenreDataset object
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
    # Create data directory
    os.makedirs(DATA_DIR, exist_ok=True)

    # Load tokenizer
    print(f"Loading tokenizer: {MODEL_NAME}")
    tokenizer = DistilBertTokenizerFast.from_pretrained(MODEL_NAME)

    # Load and prepare dataset
    df = load_goodreads_dataset()

    # Sample data
    df_sampled = sample_data(df)

    # Split into train/test
    train_df, test_df = split_data(df_sampled)

    # Encode labels
    train_labels = encode_labels(train_df)
    test_labels = encode_labels(test_df)

    # Tokenize
    print("Tokenizing training data...")
    train_texts = train_df["review_text"].tolist()
    train_dataset = tokenize_data(train_texts, train_labels, tokenizer)

    print("Tokenizing test data...")
    test_texts = test_df["review_text"].tolist()
    test_dataset = tokenize_data(test_texts, test_labels, tokenizer)

    # Save datasets using torch
    import torch
    torch.save(train_dataset, os.path.join(DATA_DIR, "train_dataset.pt"))
    torch.save(test_dataset, os.path.join(DATA_DIR, "test_dataset.pt"))

    # Save metadata
    metadata = {
        "model_name": MODEL_NAME,
        "max_length": MAX_LENGTH,
        "samples_per_genre": SAMPLES_PER_GENRE,
        "train_size": len(train_dataset),
        "test_size": len(test_dataset),
        "num_labels": NUM_LABELS,
        "label2id": LABEL2ID,
        "id2label": ID2LABEL,
    }
    with open(os.path.join(DATA_DIR, "metadata.json"), "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"\nData pipeline complete!")
    print(f"  Train samples: {len(train_dataset)}")
    print(f"  Test samples: {len(test_dataset)}")
    print(f"  Saved to: {DATA_DIR}/")


if __name__ == "__main__":
    main()
