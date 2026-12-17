# AI-Generated Text Detection Benchmark (HC3)

A reproducible NLP benchmark comparing recurrent neural networks trained from scratch (**RNN**, **LSTM**) against pretrained transformer encoders (**BERT**, **RoBERTa**) on the English Human ChatGPT Comparison Corpus (HC3)—featuring leakage-free Union-Find splitting, a raw vs. preprocessed ablation study, domain/length error analysis, and out-of-distribution (OOD) generalization testing.

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Transformers](https://img.shields.io/badge/Hugging%20Face-Transformers-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/docs/transformers)
[![Dataset: HC3](https://img.shields.io/badge/Dataset-HC3%20(English)-1B365D)](https://huggingface.co/datasets/Hello-SimpleAI/HC3)
[![Technical Report](https://img.shields.io/badge/Technical%20Report-report.pdf-2E7D32)](./report.pdf)

---

## Highlights

- **Leakage-Free Group Splitting:** Deduplicates repeated questions and reused answers across 23,865 eligible HC3 questions (47,730 balanced answers) via Union-Find into 22,205 independent groups before a source-stratified 70/10/20 split (`SEED = 42`) with verified zero cross-split text overlap.
- **Four Architectures Benchmarked:** Controlled validation sweeps (26 runs total) comparing 2-layer scratch **RNN** (3.91M params) and **LSTM** (4.10M params) against fine-tuned **`bert-base-uncased`** (110.05M params) and **`roberta-base`** (125.21M params) under frozen vs. last-2-layer encoder fine-tuning, classifier head depth, learning rate, and dropout ablations.
- **Raw vs. Preprocessed Ablation:** Evaluates every architecture on both natural text and normalized text (lowercased, punctuation/stopword-stripped, WordNet-lemmatized), quantifying a consistent **1.51–3.02 percentage point** test accuracy drop when stylistic cues are removed.
- **Granular Error & Speed-Accuracy Analysis:** Breaks down test-set failures across all 5 HC3 domains and 4 word-count buckets alongside GPU inference latency (`ms / sample`).
- **Honest OOD Generalization Audit:** Tests trained detectors on freshly written AI-style prose outside HC3 to illustrate distribution shift and document why detector probabilities cannot serve as proof of authorship.

---

## Benchmark Results (Test Set)

All 8 best validation-selected checkpoints were evaluated once on the untouched test split (**9,532 samples**: 4,766 human, 4,766 AI; positive class = AI, classification threshold = `0.5`).

| Model | Text Variant | Accuracy | Precision | Recall | Specificity | F1-score | Inf. Time (s) | ms / sample |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| RNN (scratch) | Raw | 0.9301 | 0.9395 | 0.9194 | 0.9408 | 0.9294 | 1.58 | 0.166 |
| RNN (scratch) | Preprocessed | 0.9150 | 0.9004 | 0.9333 | 0.8968 | 0.9165 | **0.79** | **0.083** |
| LSTM (scratch) | Raw | 0.9822 | 0.9750 | 0.9897 | 0.9746 | 0.9823 | 0.88 | 0.093 |
| LSTM (scratch) | Preprocessed | 0.9520 | 0.9550 | 0.9486 | 0.9553 | 0.9518 | 0.80 | 0.084 |
| BERT (`bert-base-uncased`) | Raw | 0.9935 | 0.9886 | 0.9985 | 0.9885 | 0.9935 | 18.67 | 1.959 |
| BERT (`bert-base-uncased`) | Preprocessed | 0.9714 | 0.9499 | 0.9952 | 0.9475 | 0.9720 | 17.36 | 1.821 |
| **RoBERTa (`roberta-base`)** | **Raw** | **0.9992** | **0.9985** | **0.9998** | **0.9985** | **0.9992** | 18.20 | 1.910 |
| RoBERTa (`roberta-base`) | Preprocessed | 0.9758 | 0.9642 | 0.9883 | 0.9633 | 0.9761 | 16.96 | 1.779 |

*Split summary (`SEED = 42`): Train = 16,713 questions (33,426 answers, 70.03%), Validation = 2,386 questions (4,772 answers, 10.00%), Test = 4,766 questions (9,532 answers, 19.97%).*

### Raw vs. Preprocessed Test Comparison

![Test Accuracy and F1-score comparison across all four architectures](figures/test_metrics_comparison.png)
*Test-set Accuracy and F1-score across RNN, LSTM, BERT, and RoBERTa showing the consistent advantage of preserving raw text.*

### Test-Set Confusion Matrices

![Test-set confusion matrices for all 8 evaluated models](figures/test_confusion_matrices.png)
*Confusion matrices on the 9,532-sample test split (threshold = 0.5). `RoBERTa (raw)` makes only 8 total errors (7 FP, 1 FN) vs. 62 for `BERT (raw)`.*

### Error Analysis by Domain and Length

![RoBERTa raw accuracy breakdown by HC3 domain and answer word count](figures/error_analysis_by_source_and_length.png)
*`RoBERTa (raw)` test accuracy across HC3 topic sources (left) and word-count buckets (right).*

---

## Key Findings & Generalization Limits

1. **Pretrained Transformers vs. Scratch Sequence Models:** Fine-tuning the last two encoder blocks of `roberta-base` (99.92% accuracy, 8 errors) and `bert-base-uncased` (99.35%, 62 errors) outperforms scratch `LSTM` (98.22%) and `RNN` (93.01%) by leveraging rich contextual syntax and discourse representations. However, transformers incur ~21× higher inference latency (`1.910 ms/sample` for RoBERTa vs. `0.093 ms/sample` for LSTM), making the 4.1M-parameter LSTM a lightweight alternative for high-throughput screening.
2. **Stylistic Cues Drive Detection (Preprocessing Hurts):** Lowercasing, removing punctuation/stopwords, and lemmatizing consistently degraded test accuracy across all four architectures—**RNN −1.51%**, **LSTM −3.02%**, **BERT −2.21%**, and **RoBERTa −2.34%**. Notably, scratch `LSTM (raw)` (98.22%) beat both `BERT (preprocessed)` (97.14%) and `RoBERTa (preprocessed)` (97.58%). Stripping formatting, contractions, casing, and discourse connectives removes key stylistic signals and sharply increases false positives (BERT FP: `55 → 250`; RoBERTa FP: `7 → 175`).
3. **Domain & Length Error Patterns:** `RoBERTa (raw)` achieves `1.0000` accuracy on informal/conversational `reddit_eli5` (6,658 samples) and `medicine` (492), and `0.9994` on `finance` (1,570). Nearly all errors concentrate in formal, encyclopedic human prose—`wiki_csai` (`0.9883`) and `open_qa` (`0.9936`)—and short answers under 50 words (`0.9977` accuracy, `0.9670` F1), where neutral human explanations closely resemble ChatGPT's tone.
4. **Out-of-Distribution (OOD) Limits & Ethical Caveat:** Near-perfect in-distribution accuracy on HC3 (early GPT-3.5 outputs paired against older Reddit/Wikipedia/QA corpora) does **not** translate to reliable general-purpose AI detection on newer LLMs (GPT-4+, Claude, Gemini), paraphrased text, or edited drafts. In the Notebook 04 inference demo, a newly written 2-sentence AI-style finance paragraph was classified as **Human** by all four raw models (`RNN: 0.0116`, `LSTM: 0.0216`, `BERT: 0.0200`, `RoBERTa: 0.0000`). **Model outputs are corpus-conditioned statistical estimates and must never be treated as proof of authorship.**

---

## Repository Structure

```text
ai-text-detection-benchmark/
├── notebooks/
│   ├── utils.py                        # Shared SEED, setup, preprocessing, datasets, models & plotting helpers
│   ├── 01_data_prep.ipynb              # HC3 loading, EDA, Union-Find 70/10/20 split, preprocessing & vocabularies
│   ├── 02_rnn_lstm.ipynb               # Scratch 2-layer RNN & LSTM validation experiments (12 runs)
│   ├── 03_bert_roberta.ipynb           # BERT & RoBERTa AMP FP16 fine-tuning & ablations (14 runs)
│   └── 04_evaluation_inference.ipynb   # Test evaluation, comparison plots, error analysis & predict_text()
├── data/
│   ├── hc3_all.jsonl                   # [External / Google Drive] Raw English HC3 corpus
│   └── processed/
│       ├── split_ids.json              # Tracked deterministic 70/10/20 question-level split IDs (SEED=42)
│       ├── vocab_raw.json              # Tracked train-only raw vocabulary (30,000 tokens)
│       ├── vocab_preprocessed.json     # Tracked train-only preprocessed vocabulary (30,000 tokens)
│       └── *.parquet                   # [External / Google Drive] train/val/test Parquet splits
├── checkpoints/                        # [External / Google Drive] Saved best & per-run .pt weights
├── logs/
│   ├── rnn_lstm_logs.json              # All 12 RNN/LSTM validation histories & timings
│   ├── transformer_logs.json           # All 14 BERT/RoBERTa validation histories & timings
│   ├── test_evaluation_results.json    # Final test-set metrics & GPU inference timings
│   └── test_evaluation_results.csv     # CSV summary of test-set evaluation results
├── figures/                            # Generated EDA, training curve, confusion matrix & error plots
├── report.pdf                          # Full compiled technical report (9 pages)
├── report_src.html                     # HTML source for report.pdf
├── build_report.py                     # Headless Chrome/Edge PDF build script
├── requirements.txt                    # Python dependencies
└── .gitignore                          # Excludes caches and large data/checkpoint binaries
```

---

## Quickstart & Reproducibility

### 1. Local Setup

```bash
pip install -r requirements.txt
cd notebooks
jupyter notebook
```

### 2. Google Colab (T4 GPU)

Upload or sync the repository to Google Drive (default path `MyDrive/DL_Final_Project_2_AI_Text_Detection`). Each notebook auto-detects Colab and mounts Drive automatically. After mounting Drive, change into `notebooks/` before running cells (or open the notebook from `notebooks/`) so direct imports from `utils.py` resolve cleanly:

```python
%cd /content/drive/MyDrive/DL_Final_Project_2_AI_Text_Detection/notebooks
```

### 3. Execution Order

Run the four notebooks sequentially from inside `notebooks/`:

1. [`notebooks/01_data_prep.ipynb`](notebooks/01_data_prep.ipynb) — CPU (generates splits, Parquet files, vocabularies, and EDA plots)
2. [`notebooks/02_rnn_lstm.ipynb`](notebooks/02_rnn_lstm.ipynb) — T4 GPU (12 scratch RNN/LSTM validation runs)
3. [`notebooks/03_bert_roberta.ipynb`](notebooks/03_bert_roberta.ipynb) — T4 GPU (14 BERT/RoBERTa AMP FP16 runs)
4. [`notebooks/04_evaluation_inference.ipynb`](notebooks/04_evaluation_inference.ipynb) — T4 GPU (final test evaluation, error analysis, and `predict_text` demo)

All notebooks fix `SEED = 42` and skip runs whose log entry and best checkpoint already exist, allowing interrupted sessions to resume safely.

### Checkpoints & Dataset Access

Trained `.pt` model checkpoints, the raw `data/hc3_all.jsonl` corpus, and processed `.parquet` splits are hosted externally on Google Drive due to GitHub's 100 MB file size limit (while split IDs, vocabularies, experiment logs, figures, notebooks, and the report are tracked directly in this repository):

- **Google Drive Archive:** [Download Checkpoints & Dataset](https://drive.google.com/drive/folders/12zcXGszYAB2t9n2J0QwrVYiXYPVWcDCs?usp=drive_link)

### Full Technical Report

For complete methodology, hyperparameter tables, ablation analyses, and qualitative error examples, see the compiled technical report: **[`report.pdf`](./report.pdf)**.
