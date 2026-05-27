# MLOps Assignment 2: Hugging Face Fine-Tuning & Model Deployment

A complete MLOps workflow for fine-tuning DistilBERT on the UCSD Goodreads book genre classification dataset. This project demonstrates converting a Jupyter notebook into production-ready Python scripts, tracking experiments with Weights & Biases, evaluating model performance, and publishing the trained model to Hugging Face Hub.

## Project Structure

```
├── utils.py          # Shared helpers: label maps, GenreDataset class, compute_metrics
├── data.py           # Data loading, sampling, train/test split, tokenization
├── train.py          # Model loading, Trainer setup, training loop, HF Hub push
├── eval.py           # Evaluation, classification report, W&B artifact upload
├── requirements.txt  # Pinned Python dependencies
├── .gitignore        # Excluded files and directories
└── README.md         # This file
```

## Setup Instructions

### 1. Create a virtual environment

```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure API keys

```bash
export WANDB_API_KEY=your_wandb_api_key
export HF_TOKEN=your_huggingface_token
```

### 4. Run the pipeline

Execute scripts in order:

```bash
# Step 1: Load and prepare data
python data.py

# Step 2: Train the model (with W&B tracking)
python train.py

# Step 3: Evaluate and save results
python eval.py
```

**GPU Note:** Use Google Colab (free tier) for training with GPU. If running on CPU, the scripts automatically use 200 samples per genre to keep training time manageable.

## Results

| Metric    | Score  |
|-----------|--------|
| Accuracy  | 0.4153 |
| F1 Score  | 0.3733 |
| Eval Loss | 1.9801 |

*Note: These results are from training on CPU with 200 samples per genre (18 genres). Better results can be achieved with GPU training and larger dataset.*

## Links

- **Hugging Face Model:** [https://huggingface.co/VikasVishwakarma22/distilbert-goodreads-genres](https://huggingface.co/VikasVishwakarma22/distilbert-goodreads-genres)
- **W&B Dashboard:** [https://wandb.ai/g25ait2123-indian-institute-of-technology-jodhpur/mlops-assignment2](https://wandb.ai/g25ait2123-indian-institute-of-technology-jodhpur/mlops-assignment2)

## Model Selection Rationale

DistilBERT (distilbert-base-cased) was chosen for this assignment because it offers an excellent balance between performance and efficiency. It is 40% smaller and 60% faster than the full BERT model while retaining 97% of its language understanding capabilities. This makes it ideal for fine-tuning on a classification task within the constraints of free-tier GPU resources (Google Colab). The cased variant preserves capitalization information, which can be useful for distinguishing proper nouns in book reviews. With only 66M parameters compared to BERT's 110M, DistilBERT trains faster and requires less memory, making it practical for educational MLOps workflows.

## Training Configuration

- **Model:** distilbert-base-cased
- **Dataset:** UCSD Goodreads (200 samples per genre, 8 genres)
- **Epochs:** 3
- **Batch Size:** 16
- **Learning Rate:** 3e-5
- **Max Sequence Length:** 512
- **Evaluation Strategy:** Per epoch
