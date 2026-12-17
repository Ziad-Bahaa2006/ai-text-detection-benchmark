import json
import os
import random
import re

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset

SEED = 42

_STOP_WORDS = None
_LEMMATIZER = None


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_base_dir(project_name="DL_Final_Project_2_AI_Text_Detection"):
    try:
        import google.colab  # noqa: F401
        from google.colab import drive

        drive.mount("/content/drive")
        return f"/content/drive/MyDrive/{project_name}", True
    except ImportError:
        cwd = os.getcwd()
        base_dir = os.path.dirname(cwd) if os.path.basename(cwd) == "notebooks" else cwd
        return base_dir, False


def preprocess_text(text):
    global _STOP_WORDS, _LEMMATIZER
    if _STOP_WORDS is None or _LEMMATIZER is None:
        from nltk.corpus import stopwords
        from nltk.stem import WordNetLemmatizer

        _STOP_WORDS = set(stopwords.words("english"))
        _LEMMATIZER = WordNetLemmatizer()

    cleaned = re.sub(r"[^a-z0-9\s]", " ", str(text).lower())
    tokens = [_LEMMATIZER.lemmatize(tok) for tok in cleaned.split() if tok not in _STOP_WORDS]
    return " ".join(tokens)


def tokenize_raw(text):
    return re.findall(r"\w+|[^\w\s]", str(text))


def tokenize_preprocessed(text):
    return str(text).split()


def encode_text(text, vocab_info, variant, max_len=256):
    tok_fn = tokenize_raw if variant == "raw" else tokenize_preprocessed
    token_to_id = vocab_info["token_to_id"]
    unk_id = vocab_info["unk_id"]
    ids = [token_to_id.get(tok, unk_id) for tok in tok_fn(text)[:max_len]]
    return ids if ids else [unk_id]


def load_vocabs(proc_dir):
    with open(os.path.join(proc_dir, "vocab_raw.json"), "r", encoding="utf-8") as f:
        vocab_raw = json.load(f)
    with open(os.path.join(proc_dir, "vocab_preprocessed.json"), "r", encoding="utf-8") as f:
        vocab_prep = json.load(f)
    return {"raw": vocab_raw, "preprocessed": vocab_prep}


def load_logs(path):
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def save_logs(logs_dict, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(logs_dict, f, indent=2)


def get_best_log_entry(logs, model_key, variant):
    candidates = [e for e in logs.values() if e["model"] == model_key and e["variant"] == variant]
    return max(candidates, key=lambda x: x["best_val_acc"])


class TextDataset(Dataset):
    def __init__(self, df, vocab_info, variant, max_len=256, include_labels=True):
        col = "raw_text" if variant == "raw" else "preprocessed_text"
        self.encoded = [encode_text(t, vocab_info, variant, max_len=max_len) for t in df[col]]
        self.include_labels = include_labels
        self.labels = df["label"].astype(np.float32).tolist() if include_labels else None

    def __len__(self):
        return len(self.encoded)

    def __getitem__(self, idx):
        seq = torch.tensor(self.encoded[idx], dtype=torch.long)
        if self.include_labels:
            return seq, torch.tensor(self.labels[idx], dtype=torch.float32)
        return seq


def collate_batch(batch):
    if isinstance(batch[0], tuple):
        seqs, labels = zip(*batch)
        lengths = torch.tensor([len(s) for s in seqs], dtype=torch.long)
        padded = nn.utils.rnn.pad_sequence(seqs, batch_first=True, padding_value=0)
        return padded, lengths, torch.stack(labels)
    lengths = torch.tensor([len(s) for s in batch], dtype=torch.long)
    padded = nn.utils.rnn.pad_sequence(batch, batch_first=True, padding_value=0)
    return padded, lengths


class TransformerTextDataset(Dataset):
    def __init__(self, df, variant, include_labels=True):
        col = "raw_text" if variant == "raw" else "preprocessed_text"
        self.texts = df[col].fillna("").astype(str).tolist()
        self.include_labels = include_labels
        self.labels = df["label"].astype(np.float32).tolist() if include_labels else None

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        if self.include_labels:
            return self.texts[idx], self.labels[idx]
        return self.texts[idx]


def make_collate_fn(tokenizer, max_len=256, include_labels=True):
    def collate_fn(batch):
        if include_labels:
            texts, labels = zip(*batch)
        else:
            texts = batch
        enc = tokenizer(
            list(texts),
            padding=True,
            truncation=True,
            max_length=max_len,
            return_tensors="pt",
        )
        if include_labels:
            return enc["input_ids"], enc["attention_mask"], torch.tensor(labels, dtype=torch.float32)
        return enc["input_ids"], enc["attention_mask"]

    return collate_fn


class RNNClassifier(nn.Module):
    def __init__(self, vocab_size, embed_dim=128, hidden_dim=128, num_layers=2, dropout=0.2, pad_id=0):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_id)
        self.emb_dropout = nn.Dropout(dropout)
        self.rnn = nn.RNN(
            embed_dim,
            hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.out_dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim, 1)

    def forward(self, input_ids, lengths):
        embedded = self.emb_dropout(self.embedding(input_ids))
        packed = nn.utils.rnn.pack_padded_sequence(
            embedded, lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        _, h_n = self.rnn(packed)
        last_hidden = self.out_dropout(h_n[-1])
        return self.fc(last_hidden).squeeze(-1)


class LSTMClassifier(nn.Module):
    def __init__(self, vocab_size, embed_dim=128, hidden_dim=128, num_layers=2, dropout=0.2, pad_id=0):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_id)
        self.emb_dropout = nn.Dropout(dropout)
        self.lstm = nn.LSTM(
            embed_dim,
            hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.out_dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim, 1)

    def forward(self, input_ids, lengths):
        embedded = self.emb_dropout(self.embedding(input_ids))
        packed = nn.utils.rnn.pack_padded_sequence(
            embedded, lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        _, (h_n, _) = self.lstm(packed)
        last_hidden = self.out_dropout(h_n[-1])
        return self.fc(last_hidden).squeeze(-1)


class TransformerClassifier(nn.Module):
    def __init__(self, model_name, head_type="required", dropout=0.2):
        super().__init__()
        from transformers import AutoModel

        self.encoder = AutoModel.from_pretrained(model_name)
        hidden_size = self.encoder.config.hidden_size

        if head_type == "required":
            self.classifier = nn.Sequential(
                nn.Linear(hidden_size, 512),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(512, 256),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(256, 128),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(128, 64),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(64, 1),
            )
        elif head_type == "simple":
            self.classifier = nn.Sequential(
                nn.Linear(hidden_size, 128),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(128, 1),
            )
        else:
            raise ValueError(f"Unknown head_type: {head_type}")

    def forward(self, input_ids, attention_mask):
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        first_token = outputs.last_hidden_state[:, 0, :]
        return self.classifier(first_token).squeeze(-1)


def plot_training_curves(best_runs, model_specs, save_path=None, marker_size=3):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    plot_specs = []
    for m_key, title in model_specs:
        plot_specs.append((m_key, "raw", f"{title} (Raw)"))
        plot_specs.append((m_key, "preprocessed", f"{title} (Preprocessed)"))

    for col_idx, metric in enumerate(["loss", "acc"]):
        for row_idx, (m_key, var, label) in enumerate(plot_specs):
            entry = best_runs[(m_key, var)]
            epochs = range(1, len(entry[f"train_{metric}"]) + 1)
            ax = axes[row_idx // 2, col_idx]
            linestyle = "-" if var == "raw" else "--"
            ax.plot(epochs, entry[f"train_{metric}"], linestyle=linestyle, marker="o", markersize=marker_size, label=f"{label} Train")
            ax.plot(epochs, entry[f"val_{metric}"], linestyle=linestyle, marker="x", markersize=marker_size + 1, label=f"{label} Val")

    for row_idx, (_, title_prefix) in enumerate(model_specs):
        axes[row_idx, 0].set_title(f"{title_prefix} Train vs Val Loss")
        axes[row_idx, 0].set_xlabel("Epoch")
        axes[row_idx, 0].set_ylabel("Loss")
        axes[row_idx, 0].legend(fontsize=8)
        axes[row_idx, 0].grid(alpha=0.3)

        axes[row_idx, 1].set_title(f"{title_prefix} Train vs Val Accuracy")
        axes[row_idx, 1].set_xlabel("Epoch")
        axes[row_idx, 1].set_ylabel("Accuracy")
        axes[row_idx, 1].legend(fontsize=8)
        axes[row_idx, 1].grid(alpha=0.3)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()


def plot_lr_curve(ax, logs, model_colors, lrs, lr_labels, title, key_fn=None):
    for m_key, color in model_colors:
        if key_fn is not None:
            vals = [logs[key_fn(m_key, tag)]["best_val_acc"] for tag in lr_labels]
        else:
            vals = [
                next(
                    e["best_val_acc"]
                    for e in logs.values()
                    if e["model"] == m_key and e["variant"] == "raw" and e["dropout"] == 0.2 and e["lr"] == lr
                )
                for lr in lrs
            ]
        ax.plot(lrs, vals, marker="o", linewidth=2, label=m_key.upper(), color=color)

    ax.set_xscale("log")
    ax.set_xticks(lrs)
    ax.set_xticklabels(lr_labels)
    ax.set_title(title)
    ax.set_xlabel("Learning Rate")
    ax.set_ylabel("Best Validation Accuracy")
    ax.grid(alpha=0.3)
    ax.legend()
