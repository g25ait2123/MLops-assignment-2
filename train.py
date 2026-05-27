"""
train.py — Model loading, Trainer setup, training loop, and HF Hub publishing.

Loads DistilBERT, configures the Hugging Face Trainer with W&B integration,
trains the model, and pushes the trained model to Hugging Face Hub.
"""

import os
import sys
import warnings
import torch
import wandb
from transformers import (
    DistilBertTokenizerFast,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
)

from utils import compute_metrics


# Configuration
MODEL_NAME = "distilbert-base-cased"
MAX_LENGTH = 512
DATA_DIR = "./data"
OUTPUT_DIR = "./results"
WANDB_PROJECT = "mlops-assignment2"
RUN_NAME = "distilbert-run-1"


def load_metadata():
    """Load label mappings from metadata.json created by data.py."""
    import json
    metadata_path = os.path.join(DATA_DIR, "metadata.json")
    with open(metadata_path, "r") as f:
        metadata = json.load(f)
    label2id = metadata["label2id"]
    id2label = {int(k): v for k, v in metadata["id2label"].items()}
    num_labels = metadata["num_labels"]
    return label2id, id2label, num_labels


def setup_wandb(num_labels=None):
    """
    Initialize Weights & Biases for experiment tracking.

    Returns:
        bool: True if W&B initialized successfully, False otherwise
    """
    try:
        wandb.init(
            project=WANDB_PROJECT,
            name=RUN_NAME,
            config={
                "model": MODEL_NAME,
                "epochs": 3,
                "batch_size": 16,
                "learning_rate": 3e-5,
                "max_length": MAX_LENGTH,
                "dataset": "UCSD Goodreads",
                "num_labels": num_labels or 18,
            },
        )
        print("W&B initialized successfully.")
        return True
    except Exception as e:
        warnings.warn(f"W&B unavailable. Training will continue without remote tracking: {e}")
        return False


def load_model(num_labels, label2id, id2label):
    """
    Load DistilBERT model and tokenizer.

    Args:
        num_labels: Number of classification labels
        label2id: Label to ID mapping
        id2label: ID to label mapping

    Returns:
        Tuple of (model, tokenizer, device)

    Raises:
        RuntimeError: If model/tokenizer download fails
    """
    try:
        print(f"Loading model: {MODEL_NAME} with {num_labels} labels...")
        tokenizer = DistilBertTokenizerFast.from_pretrained(MODEL_NAME)
        model = AutoModelForSequenceClassification.from_pretrained(
            MODEL_NAME,
            num_labels=num_labels,
            id2label=id2label,
            label2id=label2id,
        )

        # Move to appropriate device
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = model.to(device)
        print(f"Model loaded and moved to: {device}")

        return model, tokenizer, device
    except Exception as e:
        raise RuntimeError(f"Failed to load model: {e}")


def get_training_args(output_dir=OUTPUT_DIR, wandb_available=True):
    """
    Configure training arguments.

    Args:
        output_dir: Directory for saving checkpoints
        wandb_available: Whether W&B is available for logging

    Returns:
        TrainingArguments object
    """
    return TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=3,
        per_device_train_batch_size=8,
        per_device_eval_batch_size=16,
        learning_rate=3e-5,
        warmup_steps=100,
        weight_decay=0.01,
        logging_steps=50,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        report_to="wandb" if wandb_available else "none",
        run_name=RUN_NAME,
    )


def push_to_hub(model, tokenizer, repo_name):
    """
    Push trained model and tokenizer to Hugging Face Hub.

    Args:
        model: Trained model
        tokenizer: Tokenizer
        repo_name: Repository name (e.g., "username/distilbert-goodreads-genres")

    Raises:
        EnvironmentError: If HF_TOKEN not set
        RuntimeError: If push fails
    """
    hf_token = os.environ.get("HF_TOKEN")
    if not hf_token:
        raise EnvironmentError(
            "HF_TOKEN environment variable not set. "
            "Set it with: export HF_TOKEN=your_token"
        )

    try:
        from huggingface_hub import login
        login(token=hf_token)

        print(f"Pushing model to HF Hub: {repo_name}")
        model.push_to_hub(repo_name)
        tokenizer.push_to_hub(repo_name)

        hf_url = f"https://huggingface.co/{repo_name}"
        print(f"Model published at: {hf_url}")

        # Log URL to W&B
        if wandb.run is not None:
            wandb.run.summary["huggingface_model"] = hf_url

        return hf_url
    except Exception as e:
        raise RuntimeError(f"Failed to push model to Hub: {e}")


def main():
    """Orchestrate the training pipeline."""
    # Load saved datasets
    train_path = os.path.join(DATA_DIR, "train_dataset.pt")
    test_path = os.path.join(DATA_DIR, "test_dataset.pt")

    if not os.path.exists(train_path) or not os.path.exists(test_path):
        print("Error: Datasets not found. Run data.py first.")
        sys.exit(1)

    print("Loading preprocessed datasets...")
    train_dataset = torch.load(train_path, weights_only=False)
    test_dataset = torch.load(test_path, weights_only=False)
    print(f"  Train: {len(train_dataset)} samples")
    print(f"  Test: {len(test_dataset)} samples")

    # Load label mappings
    label2id, id2label, num_labels = load_metadata()

    # Setup W&B
    wandb_available = setup_wandb(num_labels=num_labels)

    # Load model
    model, tokenizer, device = load_model(num_labels, label2id, id2label)

    # Configure training
    training_args = get_training_args(wandb_available=wandb_available)

    # Create Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=test_dataset,
        compute_metrics=compute_metrics,
    )

    # Train
    try:
        print("\nStarting training...")
        trainer.train()
        print("Training complete!")
    except KeyboardInterrupt:
        print("\nTraining interrupted. Saving checkpoint...")
        trainer.save_model(os.path.join(OUTPUT_DIR, "interrupted_checkpoint"))
        print("Checkpoint saved.")
        wandb.finish()
        sys.exit(0)

    # Save model locally
    trainer.save_model(os.path.join(OUTPUT_DIR, "final_model"))
    tokenizer.save_pretrained(os.path.join(OUTPUT_DIR, "final_model"))

    # Push to Hugging Face Hub
    hf_token = os.environ.get("HF_TOKEN")
    if hf_token:
        try:
            # Get username from token
            from huggingface_hub import HfApi
            api = HfApi(token=hf_token)
            user_info = api.whoami()
            username = user_info["name"]
            repo_name = f"{username}/distilbert-goodreads-genres"
            push_to_hub(model, tokenizer, repo_name)
        except Exception as e:
            print(f"Warning: Could not push to Hub: {e}")
            print("You can push manually later using the saved model.")
    else:
        print("\nHF_TOKEN not set. Skipping Hub push.")
        print("To push later: export HF_TOKEN=your_token and re-run.")

    # Finish W&B run
    wandb.finish()
    print("\nTraining pipeline complete!")


if __name__ == "__main__":
    main()
