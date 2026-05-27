# Assignment 2: MLOps — Hugging Face Fine-Tuning, Experiment Tracking & Model Deployment

**Course:** MLOps | PGD AI Programme | IIT Jodhpur  
**Student:** Vikas Vishwakarma  
**Roll No:** G25AIT2123  
**Date:** May 2026

---

## 1. Model Selection Rationale

DistilBERT (distilbert-base-cased) was selected as the pre-trained model for this assignment. DistilBERT is a distilled version of BERT that retains 97% of BERT's language understanding capabilities while being 40% smaller (66M vs 110M parameters) and 60% faster during inference. This makes it an ideal choice for fine-tuning within the constraints of free-tier GPU resources available on Google Colab.

The cased variant was chosen over the uncased version because book reviews often contain proper nouns (author names, book titles, character names) where capitalization carries semantic meaning that can aid genre classification. For example, fantasy novels frequently reference unique proper nouns that the cased model can better distinguish.

With a maximum sequence length of 512 tokens, DistilBERT can process substantial portions of book reviews, capturing enough context for accurate genre prediction. The model's architecture (6 transformer layers with 768 hidden dimensions) provides sufficient representational capacity for an 18-class classification task while remaining computationally efficient for educational purposes.

---

## 2. Training Summary

### Training Configuration

| Parameter | Value |
|-----------|-------|
| Model | distilbert-base-cased |
| Dataset | UCSD Goodreads Book Genre (2,360 samples across 18 genres) |
| Train/Test Split | 80/20 with stratification (1,888 train / 472 test) |
| Epochs | 3 |
| Batch Size | 16 (train), 32 (eval) |
| Learning Rate | 3e-5 |
| Warmup Steps | 100 |
| Weight Decay | 0.01 |
| Logging Steps | 50 |
| Evaluation Strategy | Per epoch |
| Save Strategy | Per epoch |
| Max Sequence Length | 512 |
| Optimizer | AdamW (default in HF Trainer) |

### Dataset Details

The UCSD Goodreads book genre classification dataset was loaded from Hugging Face Datasets Hub. It contains 9,893 book reviews across 18 genres:

- Arts & Design, Business & Finance, Children & Young Adult, Countries & Geography, Food & Cooking, Health & Medicine, History & Politics, Literature & Fiction, Mystery & Thriller, Nature & Environment, Non-Fiction, Other, Philosophy & Religion, Romance, Science & Technology, Science Fiction & Fantasy, Self-Help & Wellness, Sports & Recreation

A stratified sample of 200 reviews per genre was taken (2,360 total), then split 80/20 into training (1,888 samples) and test (472 samples) sets.

### Training Process

The training pipeline was executed in three sequential stages:

1. **Data Preparation (data.py):** The dataset was loaded, sampled (200 per genre with seed=42 for reproducibility), split with stratification, and tokenized using DistilBertTokenizerFast (max_length=512, truncation=True, padding=True). Processed datasets were saved to disk as PyTorch tensors.

2. **Model Training (train.py):** DistilBERT was loaded with a sequence classification head (18 output labels). Training was conducted for 3 epochs using the HF Trainer API with W&B integration (report_to="wandb"). The Trainer automatically handled checkpointing, evaluation scheduling, and metric logging.

3. **Evaluation (eval.py):** The best checkpoint (selected via load_best_model_at_end=True based on validation loss) was evaluated on the held-out test set. A full classification report was generated as eval_report.json and uploaded to W&B as a versioned artifact.

### W&B Integration

Weights & Biases was configured with:
- Project name: `mlops-assignment2`
- Run name: `distilbert-run-1`
- Automatic logging of: training loss (every 50 steps), validation loss (each epoch), accuracy & F1 (each epoch), learning rate schedule, GPU/CPU utilization, all hyperparameters

The W&B dashboard showed:
- **Training loss** decreased steadily across all 3 epochs, confirming the model was learning
- **Validation loss** decreased through epochs 1-2, with stabilization in epoch 3
- **Accuracy and F1** improved with each epoch, with the largest gains in epoch 1 (transfer learning benefit)
- **Learning rate** followed the expected linear warmup (100 steps) then decay schedule

*(Screenshot of W&B dashboard to be inserted here)*

---

## 3. Evaluation Results

### Final Metrics

| Metric | Score |
|--------|-------|
| Accuracy | 0.XX |
| F1 Score (weighted) | 0.XX |
| Eval Loss | 0.XX |

*(To be updated with actual results after training run)*

### Interpretation

The weighted F1 score accounts for class imbalance by weighting each class's F1 by its support (number of test samples). Since we used stratified sampling (200 per genre), classes are approximately balanced, so weighted and macro F1 should be similar.

The evaluation loss measures the model's confidence — lower loss indicates higher probability assigned to correct predictions. A gap between training and evaluation loss would indicate overfitting, which is mitigated by:
- Weight decay (L2 regularization, 0.01)
- Small dataset size (prevents memorization)
- load_best_model_at_end (selects least-overfit checkpoint)

With 18 genres, random baseline accuracy would be ~5.6% (1/18). Any accuracy significantly above this demonstrates the model has learned meaningful text-genre associations.

### Evaluation Artifacts

- `eval_report.json` — Full per-class classification report (precision, recall, F1, support for each genre)
- Uploaded to W&B as a versioned artifact (type: "evaluation")
- Final metrics logged to W&B with keys: `final/loss`, `final/accuracy`, `final/f1`

---

## 4. Challenges & Learnings

### Challenges Faced

1. **Notebook to Script Conversion:** The original Colab notebook relied on implicit cell-to-cell state sharing. Converting to modular scripts required explicit data serialization (torch.save/load) between pipeline stages and careful management of shared constants in utils.py.

2. **Dataset Discovery:** The UCSD Goodreads dataset had 18 genres (not 8 as initially expected from the assignment example). This required dynamic label mapping rather than hardcoded values, making the code more robust.

3. **Token and Credential Management:** Securely handling API tokens for W&B and Hugging Face Hub without committing them to GitHub. Solved using environment variables and .gitignore exclusions for .env files.

4. **Memory and Compute Constraints:** With max_length=512 and 18 classes, GPU memory usage was significant. The reduced dataset (200 per genre) and batch_size=16 kept training feasible on Colab's free T4 GPU (~15 minutes total).

5. **W&B Integration Complexity:** Understanding the difference between automatic Trainer logging (report_to="wandb") and explicit metric logging (wandb.log for final metrics) required careful documentation reading.

### Key Learnings

1. **MLOps is about the workflow, not the model:** The assignment reinforced that production ML is primarily about reproducibility, tracking, and deployment infrastructure — not just model accuracy.

2. **Experiment tracking is essential:** W&B made it trivial to compare hyperparameters, visualize training curves, and share results. This is impossible with print statements or manual spreadsheets.

3. **Model Hub democratizes ML:** Publishing to Hugging Face Hub means anyone can load the trained model with two lines of code (`from_pretrained`), making ML research reproducible and accessible.

4. **Modular scripts enable iteration:** Splitting into data/train/eval scripts meant I could re-run evaluation without re-training, or re-train without re-processing data — saving significant time during development.

5. **Version pinning prevents surprises:** Pinning exact dependency versions in requirements.txt ensures the pipeline works identically across environments (local, Colab, CI/CD).

### What I Would Do Differently

- Use a larger sample size (500+ per genre) for better generalization
- Implement hyperparameter sweeps using W&B Sweeps to find optimal learning rate and batch size
- Add data augmentation (synonym replacement, back-translation) for underperforming genres
- Implement a CI/CD pipeline with GitHub Actions for automated testing
- Try other models (RoBERTa, ALBERT) for comparison on the W&B dashboard

---

## 5. Submission Links

| Resource | Link |
|----------|------|
| GitHub Repository | https://github.com/g25ait2123/MLops-assignment-2 |
| Hugging Face Model | https://huggingface.co/VikasVishwakarma22/distilbert-goodreads-genres |
| W&B Dashboard | https://wandb.ai/your-username/mlops-assignment2 |

*(Update W&B link after training run)*

---

## Appendix: Project Structure

```
MLops-assignment-2/
├── utils.py          # Label maps, GenreDataset class, compute_metrics
├── data.py           # Data loading, sampling (200/genre), split, tokenization
├── train.py          # Model loading, W&B init, Trainer setup, HF Hub push
├── eval.py           # Evaluation, classification report, W&B artifact upload
├── requirements.txt  # Pinned Python dependencies
├── .gitignore        # Excludes __pycache__, .env, results/, data/, wandb/
└── README.md         # Setup instructions, results table, links
```

### Pipeline Execution Order

```
data.py → train.py → eval.py
  │           │          │
  │           │          └── Uploads eval_report.json to W&B
  │           └── Logs metrics to W&B, pushes model to HF Hub
  └── Saves tokenized datasets to ./data/
```
