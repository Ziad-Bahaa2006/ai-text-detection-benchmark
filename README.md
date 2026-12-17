# AI-Generated Text Detection (HC3)

Binary classification project comparing RNN and LSTM models trained from scratch against pretrained BERT (`bert-base-uncased`) and RoBERTa (`roberta-base`) on the English HC3 dataset.

## Project Structure

- `data/hc3_all.jsonl`: Raw English HC3 dataset.
- `data/processed/`: Generated `train.parquet`, `val.parquet`, `test.parquet`, `split_ids.json`, `vocab_raw.json`, and `vocab_preprocessed.json`.
- `notebooks/utils.py`: Shared constants (`SEED = 42`), environment/seeding helpers, text preprocessing/tokenization, PyTorch datasets/collation, model classes, log/vocab loaders, and plotting helpers.
- `notebooks/01_data_prep.ipynb`: Data loading, EDA, leakage-free 70/10/20 split by question, raw vs preprocessed text creation, and train-only vocabulary building.
- `notebooks/02_rnn_lstm.ipynb`: Scratch RNN and LSTM training and hyperparameter experiments (validation only).
- `notebooks/03_bert_roberta.ipynb`: Pretrained BERT and RoBERTa training with FP16 mixed precision, frozen vs last-2-layer fine-tuning, and classifier head comparisons.
- `notebooks/04_evaluation_inference.ipynb`: Final test-set evaluation, comparison plots, error analysis, and `predict_text` inference function.
- `checkpoints/`: Saved best validation checkpoints (`best_{model}_{variant}.pt` and per-run checkpoints).
- `logs/`: JSON experiment logs and test evaluation tables.
- `figures/`: Generated EDA, training curve, confusion matrix, and error analysis plots.
- `report.pdf`: Final compiled technical report (built from `report_src.html` via `build_report.py`).

## Setup

Install dependencies locally if needed:

```bash
pip install -r requirements.txt
```

On Google Colab (T4 GPU runtime), upload or sync this folder to `MyDrive/DL_Final_Project_2_AI_Text_Detection`. Each notebook mounts Google Drive automatically when run in Colab. After mounting Drive on Colab, switch into the `notebooks/` directory before running cells (or open the notebook directly from `notebooks/`):

```python
%cd /content/drive/MyDrive/DL_Final_Project_2_AI_Text_Detection/notebooks
```

This ensures `from utils import ...` resolves `notebooks/utils.py` cleanly.

## Checkpoints & Dataset Access

Large trained `.pt` checkpoints, the raw `data/hc3_all.jsonl` dataset, and processed `.parquet` splits are hosted on Google Drive due to GitHub's 100 MB file size limit (while split IDs, vocabularies, experiment logs, figures, notebooks, and the report are tracked directly in this repository):

- **Google Drive Archive:** https://drive.google.com/drive/folders/12zcXGszYAB2t9n2J0QwrVYiXYPVWcDCs?usp=drive_link

## Execution Order

1. `notebooks/01_data_prep.ipynb` (runs on CPU locally or on Colab)
2. `notebooks/02_rnn_lstm.ipynb` (designed for Colab T4 GPU)
3. `notebooks/03_bert_roberta.ipynb` (designed for Colab T4 GPU)
4. `notebooks/04_evaluation_inference.ipynb` (designed for Colab T4 GPU)

All notebooks fix `SEED = 42` and skip experiments whose log entry and best checkpoint already exist, so interrupted Colab runs can resume safely.

## Disclaimer

Model predictions are probabilistic estimates trained on HC3 (GPT-3.5 era) and are not proof of authorship.
