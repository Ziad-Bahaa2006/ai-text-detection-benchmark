<div align="center">

<h1>AI-Generated Text Detection Benchmark</h1>

<p>Scratch RNN/LSTM vs. Fine-Tuned BERT/RoBERTa on HC3 — Leakage-Free Splitting, Preprocessing Ablation &amp; OOD Audit</p>

<p>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.10+"></a>
  <a href="https://pytorch.org/"><img src="https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?style=flat-square&logo=pytorch&logoColor=white" alt="PyTorch"></a>
  <a href="https://huggingface.co/docs/transformers"><img src="https://img.shields.io/badge/Transformers-Hugging%20Face-FFD21E?style=flat-square&logo=huggingface&logoColor=black" alt="Hugging Face Transformers"></a>
  <a href="https://huggingface.co/datasets/Hello-SimpleAI/HC3"><img src="https://img.shields.io/badge/Dataset-HC3%20English-1B365D?style=flat-square" alt="HC3 Dataset"></a>
</p>

<p>
  <a href="#-benchmark-results">📊 Benchmark Results</a> &middot;
  <a href="./report.pdf">📄 Technical Report</a> &middot;
  <a href="https://drive.google.com/drive/folders/12zcXGszYAB2t9n2J0QwrVYiXYPVWcDCs?usp=drive_link">💾 Checkpoints &amp; Data</a> &middot;
  <a href="#-quickstart">⚡ Quickstart</a>
</p>

</div>

---

| **99.92%** | **47,730** | **26** | **−1.5% to −3.0%** |
| :---: | :---: | :---: | :---: |
| RoBERTa Raw Acc · 8 errors / 9,532 | Balanced Answers · 0 Split Leakage | Controlled Validation Runs | Accuracy Drop on Preprocessed Text |

---

## 📊 Benchmark Results

*9,532 test samples · 50/50 Human vs. AI · threshold = 0.5*

| Model | Variant | Accuracy | F1-score | Precision | Recall | Latency (ms/sample) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| RNN (scratch) | Raw | 0.9301 | 0.9294 | 0.9395 | 0.9194 | 0.166 |
| RNN (scratch) | Preprocessed | 0.9150 | 0.9165 | 0.9004 | 0.9333 | **0.083** |
| LSTM (scratch) | Raw | 0.9822 | 0.9823 | 0.9750 | 0.9897 | 0.093 |
| LSTM (scratch) | Preprocessed | 0.9520 | 0.9518 | 0.9550 | 0.9486 | 0.084 |
| BERT (`bert-base-uncased`) | Raw | 0.9935 | 0.9935 | 0.9886 | 0.9985 | 1.959 |
| BERT (`bert-base-uncased`) | Preprocessed | 0.9714 | 0.9720 | 0.9499 | 0.9952 | 1.821 |
| **RoBERTa (`roberta-base`)** | **Raw** | **0.9992** | **0.9992** | **0.9985** | **0.9998** | 1.910 |
| RoBERTa (`roberta-base`) | Preprocessed | 0.9758 | 0.9761 | 0.9642 | 0.9883 | 1.779 |

<div align="center">
  <img src="figures/test_metrics_comparison.png" alt="Test Accuracy and F1-score: Raw vs Preprocessed" width="88%">
</div>

<details>
<summary><b>🔍 View Confusion Matrices &amp; Domain/Length Error Breakdown</b></summary>

<br>

<div align="center">
  <img src="figures/test_confusion_matrices.png" alt="Test-set confusion matrices for all 8 models" width="92%">
  <p><sub>Confusion matrices on 9,532 test samples (RoBERTa raw: 7 FP, 1 FN; BERT raw: 55 FP, 7 FN).</sub></p>
  <br>
  <img src="figures/error_analysis_by_source_and_length.png" alt="RoBERTa raw accuracy by HC3 source and word count" width="88%">
  <p><sub>RoBERTa (raw) accuracy by HC3 domain (left) and answer length bucket (right).</sub></p>
</div>

</details>

---

## 💡 Key Takeaways

- **Zero-leakage splits:** Union-Find grouped 23,865 questions into 22,205 clusters before a 70/10/20 split (`SEED = 42`).
- **Style beats normalization:** Stripping casing, punctuation, and stopwords dropped accuracy across every model (`LSTM −3.02%`, `RoBERTa −2.34%`).
- **Speed vs. accuracy trade-off:** `RoBERTa (raw)` leads (`99.92%`, `1.91 ms/sample`), while 4.1M-param `LSTM (raw)` hits `98.22%` at `21×` lower latency (`0.093 ms/sample`).
- **Where errors live:** Near-perfect on informal `reddit_eli5` (`1.0000`); errors concentrate in formal `wiki_csai` (`0.9883`) and short answers (`< 50` words).

> [!WARNING]
> **Out-of-Distribution (OOD) Limit:** High in-distribution HC3 accuracy (early GPT-3.5 vs. Reddit/Wiki) does **not** generalize to modern LLMs—all 4 raw models misclassified fresh OOD AI prose as Human in Notebook 04 (`RNN 0.0116`, `LSTM 0.0216`, `BERT 0.0200`, `RoBERTa 0.0000`).
> Detector probabilities are corpus-conditioned statistical estimates and must never be used as proof of authorship.

---

## ⚡ Quickstart

```bash
git clone https://github.com/Ziad-Bahaa2006/ai-text-detection-benchmark.git
pip install -r ai-text-detection-benchmark/requirements.txt
cd ai-text-detection-benchmark/notebooks && jupyter notebook
```

| Resource | Access |
| :--- | :--- |
| **💾 Checkpoints & Raw/Parquet Data** | [Google Drive Archive](https://drive.google.com/drive/folders/12zcXGszYAB2t9n2J0QwrVYiXYPVWcDCs?usp=drive_link) *(hosted externally due to GitHub's 100 MB limit)* |
| **📄 Full Technical Report (9 pages)** | [`report.pdf`](./report.pdf) *(full methodology, 26-run tables, ablations & error cases)* |

<details>
<summary><b>☁️ Google Colab Setup &amp; Notebook Execution Order</b></summary>

<br>

1. Sync the repo to Google Drive and switch into `notebooks/` after mounting Drive so `from utils import ...` resolves cleanly:
   ```python
   %cd /content/drive/MyDrive/<repo-folder>/notebooks
   ```
2. Run the 4 notebooks in order (`SEED = 42`; completed runs auto-skip from saved logs/checkpoints):
   - `01_data_prep.ipynb` — CPU (EDA, Union-Find 70/10/20 split, preprocessing & vocabularies)
   - `02_rnn_lstm.ipynb` — T4 GPU (12 scratch RNN/LSTM validation runs)
   - `03_bert_roberta.ipynb` — T4 GPU (14 BERT/RoBERTa AMP FP16 runs)
   - `04_evaluation_inference.ipynb` — T4 GPU (test evaluation, error analysis & `predict_text`)

</details>

<details>
<summary><b>📁 Repository Structure</b></summary>

```text
ai-text-detection-benchmark/
├── notebooks/
│   ├── utils.py                        # Shared SEED, preprocessing, datasets, models & plotting helpers
│   ├── 01_data_prep.ipynb              # HC3 loading, EDA, Union-Find split & vocabularies
│   ├── 02_rnn_lstm.ipynb               # Scratch RNN & LSTM experiments (12 runs)
│   ├── 03_bert_roberta.ipynb           # BERT & RoBERTa AMP FP16 fine-tuning (14 runs)
│   └── 04_evaluation_inference.ipynb   # Test evaluation, error analysis & single-text inference
├── data/
│   ├── hc3_all.jsonl                   # [Google Drive] Raw English HC3 dataset
│   └── processed/                      # Tracked split_ids.json & vocab_*.json; *.parquet on Drive
├── checkpoints/                        # [Google Drive] Trained .pt checkpoints
├── logs/                               # Validation histories & final test_evaluation_results.{json,csv}
├── figures/                            # Generated benchmark & error analysis plots
├── report.pdf                          # Compiled 9-page technical report
├── report_src.html                     # HTML report source
├── build_report.py                     # Headless Chrome/Edge PDF builder
└── requirements.txt                    # Python dependencies
```

</details>
