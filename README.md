# LSTM vs Transformer for News Classification

Text classification on the AG News dataset (4 categories: World, Sports, Business, Sci/Tech), comparing two approaches: recurrent models trained from scratch, and a pretrained transformer fine-tuned three different ways.

## What this does

**Part 1 — From scratch**

A byte-pair encoding tokenizer implemented from the ground up, following the GPT-2 approach: UTF-8 bytes as base tokens, then iteratively merging the most frequent adjacent pair until the vocabulary reaches 20,000 entries. That tokenizer feeds an LSTM and a bidirectional LSTM classifier, both with configurable pooling (last hidden state or masked mean over the sequence).

**Part 2 — Fine-tuning DistilBERT**

The same task, using `distilbert-base-uncased` with a classification head, trained three ways:

- **Full fine-tuning** — all 67M parameters updated
- **Frozen encoder** — only the classification head trains (~594K parameters)
- **LoRA** — low-rank adapters on the query and value projections, r=8 (~741K trainable parameters, 1.1% of the model)

**Part 3 — Comparison**

Learning curves, test accuracy, training time, and misclassified examples across all three strategies.

## Results

| Strategy | Test Accuracy | Trainable Params | Training Time |
|---|---|---|---|
| Full fine-tune | 94.59% | 67.0M | 4056s |
| LoRA (r=8) | 94.37% | 741K (1.1%) | 2717s |
| Frozen encoder | 91.33% | 594K (0.9%) | 1301s |

LoRA is the interesting result: it lands within 0.2 points of full fine-tuning while training roughly one percent of the parameters and taking a third less time. The frozen encoder is faster still but gives up three points, which suggests the task needs some adaptation of the encoder itself, not just a new head.

Looking at what each model gets wrong is also informative. Most errors cluster on the Business/Sci-Tech boundary, on stories like tech company acquisitions or IPOs that genuinely belong to both categories.

## Setup

Requires Python 3.10+.

```bash
python -m venv .venv
source .venv/bin/activate
pip install torch transformers datasets peft evaluate scikit-learn pandas numpy matplotlib regex
```

Then open the notebook:

```bash
jupyter notebook
```

The device is selected automatically: CUDA if available, then Apple MPS, then CPU.

## Running it

Run the cells in order. Part 1 depends on the tokenizer being trained first, and Part 2 is self-contained apart from the tokenizer comparison cell.

A warning on runtime: training the BPE tokenizer to a 20,000-token vocabulary over the full training set takes a long time, since each merge rescans every word. Lowering `vocab_length` when constructing the tokenizer is the easiest way to get through Part 1 quickly. The fine-tuning runs took roughly 68 minutes (full), 45 minutes (LoRA), and 22 minutes (frozen) on Apple MPS; a CUDA GPU will be considerably faster.

Random seed is fixed at 2026 throughout for reproducibility.

## Notes

The AG News dataset comes from Hugging Face (`fancyzhx/ag_news`) and is downloaded on first run. The training set is split 90/10 into train and validation; the provided test set is held out for final evaluation only.
