<div align="center">
  <img src="figures/banner.svg" alt="AI Text Detection Benchmark" width="100%">
</div>

<div align="center">
  <p>
    <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.10+"></a>
    <a href="https://pytorch.org/"><img src="https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?style=flat-square&logo=pytorch&logoColor=white" alt="PyTorch"></a>
    <a href="https://huggingface.co/docs/transformers"><img src="https://img.shields.io/badge/Transformers-Hugging%20Face-FFD21E?style=flat-square&logo=huggingface&logoColor=black" alt="Hugging Face Transformers"></a>
    <a href="https://huggingface.co/datasets/Hello-SimpleAI/HC3"><img src="https://img.shields.io/badge/Dataset-HC3%20English-1B365D?style=flat-square" alt="HC3 Dataset"></a>
  </p>
  <p>
    <a href="#results">Results</a> &middot;
    <a href="#pipeline">Pipeline</a> &middot;
    <a href="#inference">Inference</a> &middot;
    <a href="./report.pdf">Report (PDF)</a> &middot;
    <a href="https://drive.google.com/drive/folders/12zcXGszYAB2t9n2J0QwrVYiXYPVWcDCs?usp=drive_link">Checkpoints (Drive)</a>
  </p>
</div>

This repository benchmarks two recurrent classifiers trained from scratch (RNN and LSTM) against two fine-tuned transformers (`bert-base-uncased` and `roberta-base`) on the English HC3 dataset. It measures the effect of standard text normalization on detection accuracy, profiles GPU inference latency, and tests whether high HC3 test scores hold up on out-of-distribution text.

## Pipeline

HC3 contains repeated questions and reused answers across rows. Before splitting, a Union-Find pass merges any rows sharing a normalized question, human answer, or ChatGPT answer into 22,205 independent groups, then splits those groups 70/10/20 stratified by source with `SEED = 42` (33,426 train, 4,772 validation, 9,532 test answers; zero cross-split text overlap).

```mermaid
flowchart LR
    A["HC3 (23,865 Qs)"] --> B["Union-Find Clustering (22,205 groups)"]
    B --> C["70/10/20 Split (0 leakage)"]
    C --> D["Raw vs. Preprocessed"]
    D --> E["RNN / LSTM / BERT / RoBERTa (26 runs)"]
    E --> F["Test Eval & OOD Audit"]
```

## Results

All 26 hyperparameter runs (12 recurrent, 14 transformer) were selected strictly on the validation set. The 8 best checkpoints (4 architectures x 2 text variants) were evaluated once on the held-out test split (9,532 balanced samples, positive class = AI, threshold = 0.5).

| Model | Text | Accuracy | F1 | Precision | Recall | ms / sample |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| RNN | Raw | 0.9301 | 0.9294 | 0.9395 | 0.9194 | 0.166 |
| RNN | Preprocessed | 0.9150 | 0.9165 | 0.9004 | 0.9333 | **0.083** |
| LSTM | Raw | 0.9822 | 0.9823 | 0.9750 | 0.9897 | 0.093 |
| LSTM | Preprocessed | 0.9520 | 0.9518 | 0.9550 | 0.9486 | 0.084 |
| BERT | Raw | 0.9935 | 0.9935 | 0.9886 | 0.9985 | 1.959 |
| BERT | Preprocessed | 0.9714 | 0.9720 | 0.9499 | 0.9952 | 1.821 |
| **RoBERTa** | **Raw** | **0.9992** | **0.9992** | **0.9985** | **0.9998** | 1.910 |
| RoBERTa | Preprocessed | 0.9758 | 0.9761 | 0.9642 | 0.9883 | 1.779 |

<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="figures/test_metrics_comparison_dark.png">
    <source media="(prefers-color-scheme: light)" srcset="figures/test_metrics_comparison.png">
    <img alt="Test Accuracy and F1: Raw vs Preprocessed" src="figures/test_metrics_comparison.png" width="90%">
  </picture>
</div>

<details>
<summary>Confusion matrices and domain/length breakdown</summary>

<br>

<div align="center">
  <img src="figures/test_confusion_matrices.png" alt="Test-set confusion matrices for all 8 evaluated checkpoints" width="92%">
  <p><sub>Test confusion matrices on 9,532 samples. RoBERTa (raw) makes 8 errors (7 FP, 1 FN); BERT (raw) makes 62 errors (55 FP, 7 FN).</sub></p>
  <br>
  <img src="figures/error_analysis_by_source_and_length.png" alt="RoBERTa raw accuracy by HC3 source and word count" width="88%">
  <p><sub>RoBERTa (raw) test accuracy across HC3 sources (left) and answer word-count buckets (right).</sub></p>
</div>

</details>

## Notes from the runs

Removing punctuation, casing, and stopwords hurt every architecture: RNN dropped 1.51% (0.9301 to 0.9150), LSTM dropped 3.02% (0.9822 to 0.9520), BERT dropped 2.21% (0.9935 to 0.9714), and RoBERTa dropped 2.34% (0.9992 to 0.9758). On raw text, scratch LSTM (98.22%) beat both preprocessed BERT (97.14%) and preprocessed RoBERTa (97.58%). HC3 human replies carry contractions, informal punctuation, and Reddit formatting while ChatGPT answers rely on uniform punctuation and connective phrasing; stripping those tokens pushed false positives up from 55 to 250 on BERT and from 7 to 175 on RoBERTa.

There is a clear latency trade-off between model families. Fine-tuning the last two blocks of `roberta-base` (125.21M total params, 14.74M trainable) reached 99.92% accuracy at 1.910 ms/sample (18.20 s over 9,532 test samples). The 2-layer scratch LSTM (4.10M params) reached 98.22% at 0.093 ms/sample (0.88 s total), roughly 21x faster.

Errors on `RoBERTa (raw)` are not spread evenly across domains. Accuracy is 1.0000 on `reddit_eli5` (6,658 samples) and `medicine` (492), and 0.9994 on `finance` (1,570). The 8 errors cluster in encyclopedic domains (`wiki_csai` at 0.9883, `open_qa` at 0.9936) and short replies under 50 words (0.9977 accuracy, 0.9670 F1), where neutral human prose looks close to ChatGPT output.

> [!NOTE]
> **OOD caveat:** HC3 pairs early GPT-3.5 outputs with older Reddit, Wikipedia, and QA corpora. When tested in `notebooks/04_evaluation_inference.ipynb` on a freshly written two-sentence AI-style finance paragraph, all four raw models predicted Human with very low AI probability (RNN 0.0116, LSTM 0.0216, BERT 0.0200, RoBERTa 0.0000). High HC3 test accuracy reflects dataset-specific style cues rather than general AI detection, and probabilities should not be treated as proof of authorship.

## Inference

`notebooks/04_evaluation_inference.ipynb` exposes `predict_text(text, model_type, variant, threshold=0.5)`, which loads the saved checkpoint and matching vocabulary or Hugging Face tokenizer and returns `(predicted_class, ai_probability)`.

```python
samples = [
    ("Human-style sample", "Honestly I just keep my emergency fund in a high yield savings account and toss whatever is left into an index fund every payday, nothing fancy."),
    ("AI-style sample (OOD)", "An index fund is a type of mutual fund or exchange-traded fund designed to track the performance of a specific market benchmark. It offers broad diversification, lower expense ratios, and consistent long-term returns compared to actively managed funds."),
]

for title, txt in samples:
    for m in ["rnn", "lstm", "bert", "roberta"]:
        pred, prob = predict_text(txt, model_type=m, variant="raw")
        print(f"{title} | {m.upper():7s} (raw): pred={'AI (1)' if pred else 'Human (0)'} | ai_prob={prob:.4f}")
```

Actual output from Notebook 04:

```text
=== Human-style sample ===
  RNN     (raw): pred=Human (0) | ai_prob=0.0206
  LSTM    (raw): pred=Human (0) | ai_prob=0.0002
  BERT    (raw): pred=Human (0) | ai_prob=0.0000
  ROBERTA (raw): pred=Human (0) | ai_prob=0.0000

=== AI-style sample (OOD) ===
  RNN     (raw): pred=Human (0) | ai_prob=0.0116
  LSTM    (raw): pred=Human (0) | ai_prob=0.0216
  BERT    (raw): pred=Human (0) | ai_prob=0.0200
  ROBERTA (raw): pred=Human (0) | ai_prob=0.0000
```

## Setup

```bash
git clone https://github.com/Ziad-Bahaa2006/ai-text-detection-benchmark.git
pip install -r ai-text-detection-benchmark/requirements.txt
cd ai-text-detection-benchmark/notebooks && jupyter notebook
```

- Full technical report (9 pages): [`report.pdf`](./report.pdf)
- Saved `.pt` checkpoints and raw/parquet dataset files (hosted externally due to GitHub's 100 MB limit): [Google Drive Archive](https://drive.google.com/drive/folders/12zcXGszYAB2t9n2J0QwrVYiXYPVWcDCs?usp=drive_link)

<details>
<summary>Google Colab notes and notebook order</summary>

<br>

After mounting Google Drive in Colab, move into `notebooks/` so direct imports from `utils.py` resolve without path hacks:

```python
%cd /content/drive/MyDrive/<repo-folder>/notebooks
```

Run the notebooks in order (`SEED = 42`; runs already present in `logs/` and `checkpoints/` are skipped automatically):

1. `01_data_prep.ipynb` (CPU): dataset loading, EDA, Union-Find 70/10/20 split, preprocessing, train-only vocabularies.
2. `02_rnn_lstm.ipynb` (T4 GPU): 12 scratch RNN and LSTM validation runs.
3. `03_bert_roberta.ipynb` (T4 GPU): 14 BERT and RoBERTa AMP FP16 runs (frozen vs. last-2 layers, head depth, LR, dropout).
4. `04_evaluation_inference.ipynb` (T4 GPU): held-out test evaluation, error analysis, and `predict_text` demo.

</details>

<details>
<summary>Repository layout</summary>

```text
ai-text-detection-benchmark/
├── notebooks/
│   ├── utils.py                        # Shared SEED, preprocessing, datasets, models, and plot helpers
│   ├── 01_data_prep.ipynb              # HC3 loading, EDA, Union-Find split, vocabularies
│   ├── 02_rnn_lstm.ipynb               # Scratch RNN and LSTM runs (12 configs)
│   ├── 03_bert_roberta.ipynb           # BERT and RoBERTa AMP FP16 runs (14 configs)
│   └── 04_evaluation_inference.ipynb   # Test evaluation, error analysis, predict_text()
├── data/
│   ├── hc3_all.jsonl                   # [Google Drive] Raw English HC3 JSONL
│   └── processed/                      # Tracked split_ids.json and vocab_*.json; *.parquet on Drive
├── checkpoints/                        # [Google Drive] Saved .pt model weights
├── logs/                               # Validation histories and test_evaluation_results.{json,csv}
├── figures/                            # SVG banner, light/dark benchmark charts, confusion matrices
├── report.pdf                          # 9-page compiled technical report
├── report_src.html                     # Report HTML source
├── build_report.py                     # Headless Chrome/Edge PDF build script
└── requirements.txt                    # Python dependencies
```

</details>
