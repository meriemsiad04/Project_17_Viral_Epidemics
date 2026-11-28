"""Transformer encoder that extracts symptom signals from tweets.

Pipeline
--------
1. Clean tweets (URLs, mentions) and train a multilingual BPE tokenizer on them.
2. Weak labels from ``lexicon.weak_labels`` (5 symptom classes, multi-label).
3. Train a small Transformer encoder from scratch (PyTorch). During training,
   the lexicon trigger words are *randomly deleted* from half of the positive
   examples ("trigger dropout"), which forces the model to use the context
   (e.g. "I can't stop ... since Monday") instead of memorising the keywords.
4. Evaluate on (a) clean held-out tweets and (b) held-out tweets whose trigger
   words were removed: there, the lexicon scores 0 by construction, so any
   recall shows what the Transformer learned beyond the keywords.
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from . import lexicon
from .config import SEED, TRANSFORMER_DIR

_URL = re.compile(r"https?://\S+|www\.\S+")
_MENTION = re.compile(r"@\w+")
_SPACE = re.compile(r"\s+")


def clean_text(t: str) -> str:
    t = _URL.sub(" ", str(t))
    t = _MENTION.sub(" @user ", t)
    t = t.replace("#", " ")
    return _SPACE.sub(" ", t).strip().lower()


# --------------------------------------------------------------------------- #
# Tokenizer
# --------------------------------------------------------------------------- #
def train_tokenizer(texts, vocab_size: int = 16000):
    from tokenizers import Tokenizer, models, normalizers, pre_tokenizers, trainers

    tok = Tokenizer(models.BPE(unk_token="[UNK]"))
    tok.normalizer = normalizers.NFKC()
    tok.pre_tokenizer = pre_tokenizers.Sequence(
        [pre_tokenizers.Whitespace(), pre_tokenizers.Digits(individual_digits=False)]
    )
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size, min_frequency=3, special_tokens=["[PAD]", "[UNK]", "[CLS]"]
    )
    tok.train_from_iterator(texts, trainer=trainer)
    return tok


def encode(tok, texts, max_len: int) -> np.ndarray:
    cls_id = tok.token_to_id("[CLS]")
    ids = np.zeros((len(texts), max_len), dtype=np.int64)  # 0 = [PAD]
    for i, enc in enumerate(tok.encode_batch(list(texts))):
        seq = [cls_id] + enc.ids[: max_len - 1]
        ids[i, : len(seq)] = seq
    return ids


# --------------------------------------------------------------------------- #
# Model
# --------------------------------------------------------------------------- #
@dataclass
class TransformerConfig:
    vocab_size: int = 16000
    max_len: int = 64
    d_model: int = 128
    n_heads: int = 4
    n_layers: int = 2
    d_ff: int = 256
    dropout: float = 0.1
    n_classes: int = len(lexicon.SYMPTOM_CLASSES)


class SymptomTransformer(nn.Module):
    """Token + position embeddings -> N encoder layers -> [CLS] & mean pooling -> logits."""

    def __init__(self, cfg: TransformerConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model, padding_idx=0)
        self.pos_emb = nn.Embedding(cfg.max_len, cfg.d_model)
        layer = nn.TransformerEncoderLayer(
            cfg.d_model, cfg.n_heads, cfg.d_ff, cfg.dropout, batch_first=True, norm_first=True
        )
        self.encoder = nn.TransformerEncoder(layer, cfg.n_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(cfg.d_model)
        self.head = nn.Sequential(nn.Dropout(cfg.dropout), nn.Linear(2 * cfg.d_model, cfg.n_classes))

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        pad = ids.eq(0)
        pos = torch.arange(ids.size(1), device=ids.device).unsqueeze(0)
        x = self.tok_emb(ids) * math.sqrt(self.cfg.d_model) + self.pos_emb(pos)
        x = self.norm(self.encoder(x, src_key_padding_mask=pad))
        keep = (~pad).unsqueeze(-1).float()
        mean = (x * keep).sum(1) / keep.sum(1).clamp(min=1.0)
        return self.head(torch.cat([x[:, 0], mean], dim=-1))


# --------------------------------------------------------------------------- #
# Training
# --------------------------------------------------------------------------- #
def _f1(y, p):
    tp = ((y == 1) & (p == 1)).sum(0)
    fp = ((y == 0) & (p == 1)).sum(0)
    fn = ((y == 1) & (p == 0)).sum(0)
    prec = tp / np.maximum(tp + fp, 1)
    rec = tp / np.maximum(tp + fn, 1)
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-9)
    return prec, rec, f1


def train(texts: list[str], out_dir: Path = TRANSFORMER_DIR, epochs: int = 15, log=print) -> dict:
    """Train tokenizer + Transformer on weakly-labelled tweets. Returns metrics."""
    rng = np.random.default_rng(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(max(1, torch.get_num_threads()))
    out_dir.mkdir(parents=True, exist_ok=True)

    cleaned = [clean_text(t) for t in texts]
    y_all = np.array([lexicon.weak_labels(t) for t in cleaned], dtype=np.float32)
    pos_idx = np.where(y_all.sum(1) > 0)[0]
    neg_idx = np.where(y_all.sum(1) == 0)[0]
    neg_idx = rng.choice(neg_idx, size=min(len(neg_idx), 3 * len(pos_idx)), replace=False)
    idx = rng.permutation(np.concatenate([pos_idx, neg_idx]))
    log(f"Weak labels: {len(pos_idx)} positive tweets, {len(neg_idx)} negatives sampled")

    log("Training BPE tokenizer...")
    tok = train_tokenizer(cleaned)
    tok.save(str(out_dir / "tokenizer.json"))

    cfg = TransformerConfig(vocab_size=tok.get_vocab_size())
    sub = [cleaned[i] for i in idx]
    stripped = [lexicon.remove_triggers(t) for t in sub]
    X_clean = encode(tok, sub, cfg.max_len)
    X_strip = encode(tok, stripped, cfg.max_len)
    Y = y_all[idx]

    n = len(idx)
    n_tr, n_va = int(0.8 * n), int(0.1 * n)
    tr, va, te = np.arange(n_tr), np.arange(n_tr, n_tr + n_va), np.arange(n_tr + n_va, n)

    model = SymptomTransformer(cfg)
    pos_rate = Y[tr].mean(0)
    pos_weight = torch.tensor(np.clip((1 - pos_rate) / np.maximum(pos_rate, 1e-6), 1, 15), dtype=torch.float32)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
    bs = 128
    steps = epochs * math.ceil(len(tr) / bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=steps, pct_start=0.1)

    history = []
    for ep in range(epochs):
        model.train()
        perm = rng.permutation(tr)
        tot = 0.0
        for b in range(0, len(perm), bs):
            bi = perm[b : b + bs]
            # trigger dropout: 50% of samples use the keyword-stripped text
            use_strip = rng.random(len(bi)) < 0.5
            xb = np.where(use_strip[:, None], X_strip[bi], X_clean[bi])
            logits = model(torch.from_numpy(xb))
            loss = loss_fn(logits, torch.from_numpy(Y[bi]))
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tot += loss.item() * len(bi)
        va_p = predict_ids(model, X_clean[va])
        _, _, f1 = _f1(Y[va], (va_p >= 0.5).astype(int))
        history.append({"epoch": ep + 1, "train_loss": tot / len(tr), "val_macro_f1": float(f1.mean())})
        log(f"epoch {ep + 1}/{epochs}  loss={tot / len(tr):.4f}  val macro-F1={f1.mean():.3f}")

    # ---- evaluation -------------------------------------------------------
    p_clean = predict_ids(model, X_clean[te])
    p_strip = predict_ids(model, X_strip[te])
    prec, rec, f1 = _f1(Y[te], (p_clean >= 0.5).astype(int))
    pos_te = Y[te].sum(1) > 0
    # context-only: positives with their trigger words removed
    ctx_rec = ((p_strip[pos_te] >= 0.5) & (Y[te][pos_te] == 1)).sum(0) / np.maximum(Y[te][pos_te].sum(0), 1)
    any_ctx_recall = float(((p_strip[pos_te] >= 0.5).any(1)).mean())
    any_fpr = float(((p_clean[~pos_te] >= 0.5).any(1)).mean())

    metrics = {
        "n_train": int(len(tr)), "n_val": int(len(va)), "n_test": int(len(te)),
        "history": history,
        "per_class": {
            c: {"precision": float(prec[i]), "recall": float(rec[i]), "f1": float(f1[i]),
                "context_only_recall": float(ctx_rec[i]), "support": int(Y[te][:, i].sum())}
            for i, c in enumerate(lexicon.SYMPTOM_CLASSES)
        },
        "macro_f1": float(f1.mean()),
        "context_only_any_recall": any_ctx_recall,
        "lexicon_context_only_any_recall": 0.0,
        "false_positive_rate_on_negatives": any_fpr,
        "config": asdict(cfg),
    }
    torch.save(model.state_dict(), out_dir / "model.pt")
    (out_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2))
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    return metrics


@torch.no_grad()
def predict_ids(model: SymptomTransformer, X: np.ndarray, bs: int = 512) -> np.ndarray:
    model.eval()
    out = []
    for b in range(0, len(X), bs):
        out.append(torch.sigmoid(model(torch.from_numpy(X[b : b + bs]))).numpy())
    return np.concatenate(out) if out else np.zeros((0, model.cfg.n_classes))


# --------------------------------------------------------------------------- #
# Inference wrapper (used by the app and the agent)
# --------------------------------------------------------------------------- #
class SymptomExtractor:
    def __init__(self, model_dir: Path = TRANSFORMER_DIR):
        from tokenizers import Tokenizer

        cfg = TransformerConfig(**json.loads((model_dir / "config.json").read_text()))
        self.tok = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
        self.model = SymptomTransformer(cfg)
        self.model.load_state_dict(torch.load(model_dir / "model.pt", map_location="cpu"))
        self.model.eval()
        self.cfg = cfg
        self.classes = lexicon.SYMPTOM_CLASSES

    def predict(self, texts: list[str]) -> np.ndarray:
        X = encode(self.tok, [clean_text(t) for t in texts], self.cfg.max_len)
        return predict_ids(self.model, X)

    @torch.no_grad()
    def token_importance(self, text: str) -> tuple[list[str], np.ndarray]:
        """Occlusion: drop in the max class probability when each token is masked."""
        cleaned = clean_text(text)
        enc = self.tok.encode(cleaned)
        toks = enc.tokens[: self.cfg.max_len - 1]
        base = encode(self.tok, [cleaned], self.cfg.max_len)
        p0 = predict_ids(self.model, base)[0]
        k = int(p0.argmax())
        batch = np.repeat(base, len(toks), axis=0)
        unk = self.tok.token_to_id("[UNK]")
        for i in range(len(toks)):
            batch[i, i + 1] = unk
        p = predict_ids(self.model, batch)[:, k] if len(toks) else np.zeros(0)
        return toks, np.clip(p0[k] - p, 0, None)
