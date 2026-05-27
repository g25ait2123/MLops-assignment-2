"""
eval.py — Evaluation, metrics computation, and results saving.

Evaluates the trained model on the test set, computes metrics,
generates a classification report, and uploads results to W&B.
"""

import os
import sys
import json
import torch
import wandb
import numpy as np
from sklearn.metrics import classification_report, accuracy_score, f1_score
from transformers import (
    DistilBertTokenizerFast,
    AutoModelForSequenceClassification,
    Trainer,
    TrainingArguments,
)

from utils import compute_metrics


# Configuration
MODEL_DIR = "./results/final_model"
DATA_DIR = "./data"
WANDB_PROJECT = "mlops-assignment2"
RUN_NAME = "distilbert-eval"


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


def evaluate_model(trainer, test_dataset):
    """
    Run evaluation on the test set.

    Args:
        trainer: Hugging Face Trainer instance
        test_dataset: Test GenreDataset

    Returns:
        dict with evaluation metrics (eval_loss, eval_accuracy, eval_f1)
    """
    print("Running evaluation...")
    eval_results = trainer.evaluate()
    print(f"  Loss: {eval_results['eval_loss']:.4f}")
    print(f"  Accuracy: {eval_results['eval_accuracy']:.4f}")
    print(f"  F1: {eval_results['eval_f1']:.4f}")
    return eval_results


def generate_report(predictions, labels, id2label):
    """
    Generate sklearn classification report as a dictionary.

    Args:
        predictions: Array of predicted class indices
        labels: Array of true class indices
        id2label: Dict mapping indices to genre names

    Returns:
        dict: Classification report with per-class and aggregate metrics
    """
    target_names = [id2label[i] for i in range(len(id2label))]
    report = classification_report(
        labels, predictions, target_names=target_names, output_dict=True
    )
    return report


def save_report(report, path="eval_report.json"):
    """
    Save classification report as JSON file.

    Args:
        report: Classification report dict
        path: Output file path
    """
    with open(path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"Classification report saved to: {path}")


def upload_artifact(filepath, artifact_name="eval-report", artifact_type="evaluation"):
    """
    Upload file to W&B as a versioned artifact.

    Args:
        filepath: Path to file to upload
        artifact_name: Name for the W&B artifact
        artifact_type: Type of artifact
    """
    try:
        artifact = wandb.Artifact(artifact_name, type=artifact_type)
        artifact.add_file(filepath)
        wandb.log_artifact(artifact)
        print(f"Artifact uploaded to W&B: {artifact_name}")
    except Exception as e:
        print(f"Warning: Failed to upload artifact to W&B: {e}")
        print(f"  eval_report.json saved locally at: {filepath}")


def main():
    """Orchestrate the evaluation pipeline."""
    # Check prerequisites
    if not os.path.exists(MODEL_DIR):
        print(f"Error: No trained model found at {MODEL_DIR}. Run train.py first.")
        sys.exit(1)

    test_path = os.path.join(DATA_DIR, "test_dataset.pt")
    if not os.path.exists(test_path):
        print(f"Error: No test dataset found at {test_path}. Run data.py first.")
        sys.exit(1)

    # Initialize W&B
    try:
        wandb.init(
            project=WANDB_PROJECT,
            name=RUN_NAME,
            config={"task": "evaluation"},
        )
        wandb_available = True
    except Exception as e:
        print(f"Warning: W&B unavailable: {e}")
        wandb_available = False

    # Load label mappings
    label2id, id2label, num_labels = load_metadata()

    # Load model and tokenizer
    print(f"Loading trained model from: {MODEL_DIR}")
    tokenizer = DistilBertTokenizerFast.from_pretrained(MODEL_DIR)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    # Load test dataset
    print("Loading test dataset...")
    test_dataset = torch.load(test_path, weights_only=False)
    print(f"  Test samples: {len(test_dataset)}")

    # Create Trainer for evaluation
    training_args = TrainingArguments(
        output_dir="./eval_results",
        per_device_eval_batch_size=32,
        report_to="wandb" if wandb_available else "none",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        eval_dataset=test_dataset,
        compute_metrics=compute_metrics,
    )

    # Run evaluation
    eval_results = evaluate_model(trainer, test_dataset)

    # Log final metrics to W&B
    if wandb_available:
        wandb.log({
            "final/loss": eval_results["eval_loss"],
            "final/accuracy": eval_results["eval_accuracy"],
            "final/f1": eval_results["eval_f1"],
        })

    # Generate predictions for classification report
    print("\nGenerating classification report...")
    predictions_output = trainer.predict(test_dataset)
    preds = np.argmax(predictions_output.predictions, axis=1)
    labels = [test_dataset[i]["labels"].item() for i in range(len(test_dataset))]

    # Generate and save report
    report = generate_report(preds, labels, id2label)
    save_report(report)

    # Upload artifact to W&B
    if wandb_available:
        upload_artifact("eval_report.json")

    # Print summary
    print("\n" + "=" * 50)
    print("EVALUATION RESULTS")
    print("=" * 50)
    print(f"  Accuracy: {eval_results['eval_accuracy']:.4f}")
    print(f"  F1 Score: {eval_results['eval_f1']:.4f}")
    print(f"  Eval Loss: {eval_results['eval_loss']:.4f}")
    print("=" * 50)

    # Finish W&B
    if wandb_available:
        wandb.finish()

    print("\nEvaluation pipeline complete!")


if __name__ == "__main__":
    main()
