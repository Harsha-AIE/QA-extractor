"""
GRU-only Seq2Seq QA baseline (Generative)
Encoder: BiGRU
Decoder: UniGRU + Bahdanau Attention
Dataset: SQuAD 1.1 (rajpurkar/squad)

Metrics:
- EM (Exact Match)
- F1 (token overlap)
- BLEU-4
- ROUGE-1 / ROUGE-2 / ROUGE-L

Optimized for ~60 mins training on GPU.
"""

import re
import json
import math
import numpy as np
from pathlib import Path
from collections import Counter
from datetime import datetime

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from tqdm import tqdm


# ============================================================
# CONFIG (≈ 60 mins)
# ============================================================
class Config:
    # -----------------------------
    # DATASET SIZE (main time control)
    # -----------------------------
    train_size = 75000     # was 20000
    val_size = 8000        # was 3000
    test_size = 2000       # optional

    # -----------------------------
    # VOCAB / EMBEDDINGS
    # -----------------------------
    embedding_dim = 256    # slightly stronger than 200
    vocab_size = 30000     # better coverage for SQuAD

    # -----------------------------
    # MODEL
    # -----------------------------
    encoder_hidden = 256
    decoder_hidden = 512
    encoder_layers = 1
    decoder_layers = 1
    dropout = 0.25

    # -----------------------------
    # LENGTHS (increase compute)
    # -----------------------------
    max_input_len = 320    # was 192
    max_target_len = 40    # was 32

    # -----------------------------
    # TRAINING
    # -----------------------------
    batch_size = 12        # 3050 safe (16 may OOM at 320 tokens)
    epochs = 8
    learning_rate = 3e-4
    grad_clip = 5.0
    label_smoothing = 0.1

    early_stopping_patience = 2   # keep it, but see note below

    # -----------------------------
    # DEVICE
    # -----------------------------
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = True

    # -----------------------------
    # TOKENS
    # -----------------------------
    PAD_TOKEN = "<PAD>"
    UNK_TOKEN = "<UNK>"
    SOS_TOKEN = "<SOS>"
    EOS_TOKEN = "<EOS>"


    # -----------------------------
    # PATHS
    # -----------------------------
    models_dir = Path("output")
    run_name = datetime.now().strftime("%Y%m%d_%H%M%S")
    model_path = models_dir / f"gru_seq2seq_1hr_{run_name}.pt"
    vocab_path = models_dir / f"vocab_gru_seq2seq_1hr_{run_name}.json"
    results_path = models_dir / f"results_gru_seq2seq_1hr_{run_name}.json"

    def __init__(self):
        self.models_dir.mkdir(exist_ok=True)


# ============================================================
# TOKENIZER
# ============================================================
def simple_tokenize(text: str):
    return re.findall(r"[A-Za-z]+|\d+|[^\w\s]", text.lower())


# ============================================================
# VOCAB
# ============================================================
class Vocabulary:
    def __init__(self, config: Config):
        self.config = config
        self.word2idx = {
            config.PAD_TOKEN: 0,
            config.UNK_TOKEN: 1,
            config.SOS_TOKEN: 2,
            config.EOS_TOKEN: 3,
        }
        self.idx2word = {v: k for k, v in self.word2idx.items()}
        self.counter = Counter()

    def build_from_texts(self, texts):
        for t in tqdm(texts, desc="Building vocab"):
            self.counter.update(simple_tokenize(t))

        most_common = self.counter.most_common(self.config.vocab_size - 4)
        for w, _ in most_common:
            if w not in self.word2idx:
                idx = len(self.word2idx)
                self.word2idx[w] = idx
                self.idx2word[idx] = w
        return self

    def encode(self, text, max_len=None):
        toks = simple_tokenize(text)
        if max_len:
            toks = toks[:max_len]
        return [self.word2idx.get(t, self.word2idx[self.config.UNK_TOKEN]) for t in toks]

    def decode(self, ids):
        out = []
        for i in ids:
            if i in (
                self.word2idx[self.config.PAD_TOKEN],
                self.word2idx[self.config.SOS_TOKEN],
                self.word2idx[self.config.EOS_TOKEN],
            ):
                continue
            out.append(self.idx2word.get(int(i), self.config.UNK_TOKEN))
        return " ".join(out)

    def save(self, path: Path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"word2idx": self.word2idx, "idx2word": self.idx2word}, f, indent=2)


# ============================================================
# DATASET
# ============================================================
class SQuADDataset(Dataset):
    def __init__(self, data, vocab: Vocabulary, config: Config):
        self.data = data
        self.vocab = vocab
        self.config = config

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]

        question = item["question"]
        context = item["context"]
        answer = item["answers"]["text"][0]

        input_text = f"question: {question} context: {context}"
        target_text = answer

        input_ids = self.vocab.encode(input_text, self.config.max_input_len)
        target_ids = (
            [self.vocab.word2idx[self.config.SOS_TOKEN]]
            + self.vocab.encode(target_text, self.config.max_target_len - 2)
            + [self.vocab.word2idx[self.config.EOS_TOKEN]]
        )

        return {
            "input_ids": input_ids,
            "target_ids": target_ids,
            "input_len": len(input_ids),
            "target_len": len(target_ids),
            "answer_text": target_text,
        }


def collate_fn(batch, config: Config, vocab: Vocabulary):
    pad_id = vocab.word2idx[config.PAD_TOKEN]

    input_lens = [b["input_len"] for b in batch]
    target_lens = [b["target_len"] for b in batch]

    max_in = max(input_lens)
    max_tg = max(target_lens)

    input_pad, target_pad, answers = [], [], []

    for b in batch:
        inp = b["input_ids"] + [pad_id] * (max_in - len(b["input_ids"]))
        tgt = b["target_ids"] + [pad_id] * (max_tg - len(b["target_ids"]))
        input_pad.append(inp)
        target_pad.append(tgt)
        answers.append(b["answer_text"])

    return {
        "input_ids": torch.LongTensor(input_pad),
        "target_ids": torch.LongTensor(target_pad),
        "input_lens": torch.LongTensor(input_lens),
        "answers": answers,
    }


# ============================================================
# ATTENTION
# ============================================================
class BahdanauAttention(nn.Module):
    def __init__(self, encoder_out_dim, decoder_hidden):
        super().__init__()
        self.W_h = nn.Linear(encoder_out_dim, decoder_hidden, bias=False)
        self.W_s = nn.Linear(decoder_hidden, decoder_hidden, bias=False)
        self.v = nn.Linear(decoder_hidden, 1, bias=False)

    def forward(self, decoder_hidden, encoder_outputs, mask=None):
        # encoder_outputs: (B, T, enc_out_dim)
        B, T, _ = encoder_outputs.size()
        dec = decoder_hidden.unsqueeze(1).expand(-1, T, -1)

        scores = self.v(torch.tanh(self.W_h(encoder_outputs) + self.W_s(dec))).squeeze(-1)

        if mask is not None:
            mask_value = torch.tensor(-1e4, dtype=scores.dtype, device=scores.device)
            scores = scores.masked_fill(mask == 0, mask_value)

        attn = F.softmax(scores, dim=1)
        context = torch.bmm(attn.unsqueeze(1), encoder_outputs).squeeze(1)
        return context, attn


# ============================================================
# MODEL
# ============================================================
class EncoderGRU(nn.Module):
    def __init__(self, vocab_size, embedding_dim, hidden_size, num_layers, dropout):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.gru = nn.GRU(
            embedding_dim,
            hidden_size,
            num_layers=num_layers,
            bidirectional=True,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, input_ids, input_lens):
        emb = self.dropout(self.embedding(input_ids))
        packed = pack_padded_sequence(emb, input_lens.cpu(), batch_first=True, enforce_sorted=False)
        outputs, hidden = self.gru(packed)
        outputs, _ = pad_packed_sequence(outputs, batch_first=True)
        return outputs, hidden


class DecoderGRU(nn.Module):
    def __init__(self, vocab_size, embedding_dim, decoder_hidden, encoder_hidden, num_layers, dropout):
        super().__init__()

        # encoder is bidirectional => outputs dim = 2 * encoder_hidden
        self.enc_out_dim = encoder_hidden * 2

        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)

        self.attention = BahdanauAttention(self.enc_out_dim, decoder_hidden)

        self.gru = nn.GRU(
            embedding_dim + self.enc_out_dim,
            decoder_hidden,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
        )

        self.out = nn.Linear(decoder_hidden, vocab_size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, input_token, hidden, encoder_outputs, encoder_mask):
        # input_token: (B, 1)
        emb = self.dropout(self.embedding(input_token))  # (B, 1, emb)

        context, attn = self.attention(hidden[-1], encoder_outputs, encoder_mask)  # (B, enc_out_dim)
        gru_in = torch.cat([emb, context.unsqueeze(1)], dim=2)  # (B, 1, emb + enc_out_dim)

        output, hidden = self.gru(gru_in, hidden)
        logits = self.out(output.squeeze(1))
        return logits, hidden, attn


class Seq2SeqQA_GRU(nn.Module):
    def __init__(self, config: Config, vocab_size: int):
        super().__init__()
        self.config = config

        self.encoder = EncoderGRU(
            vocab_size, config.embedding_dim, config.encoder_hidden,
            config.encoder_layers, config.dropout
        )

        self.decoder = DecoderGRU(
            vocab_size, config.embedding_dim, config.decoder_hidden,
            config.encoder_hidden, config.decoder_layers, config.dropout
        )

        # IMPORTANT FIX:
        # encoder hidden is bidirectional => 2 * encoder_hidden per layer
        bridge_in = config.encoder_hidden * 2 * config.encoder_layers
        bridge_out = config.decoder_hidden * config.decoder_layers

        self.bridge = nn.Linear(bridge_in, bridge_out)

    def encode(self, input_ids, input_lens):
        enc_out, enc_hidden = self.encoder(input_ids, input_lens)

        max_len = enc_out.size(1)
        encoder_mask = (
            torch.arange(max_len, device=input_ids.device).unsqueeze(0)
            < input_lens.to(input_ids.device).unsqueeze(1)
        )

        # enc_hidden: (layers*2, B, enc_hidden)
        B = input_ids.size(0)
        enc_hidden_flat = enc_hidden.permute(1, 0, 2).contiguous().view(B, -1)  # (B, 2*enc_hidden)

        dec_hidden = self.bridge(enc_hidden_flat)  # (B, decoder_hidden)
        dec_hidden = dec_hidden.view(B, self.config.decoder_layers, self.config.decoder_hidden)
        dec_hidden = dec_hidden.permute(1, 0, 2).contiguous()  # (layers, B, hidden)

        return enc_out, dec_hidden, encoder_mask

    def forward(self, input_ids, input_lens, target_ids=None, teacher_forcing_ratio=0.5):
        B = input_ids.size(0)
        enc_out, dec_hidden, enc_mask = self.encode(input_ids, input_lens)

        max_tgt_len = target_ids.size(1) if target_ids is not None else self.config.max_target_len

        sos_id = 2
        dec_in = torch.full((B, 1), sos_id, dtype=torch.long, device=input_ids.device)

        outputs = []

        for t in range(max_tgt_len - 1):
            logits, dec_hidden, _ = self.decoder(dec_in, dec_hidden, enc_out, enc_mask)
            outputs.append(logits.unsqueeze(1))

            if target_ids is not None and torch.rand(1).item() < teacher_forcing_ratio:
                dec_in = target_ids[:, t].unsqueeze(1)
            else:
                dec_in = logits.argmax(dim=1).unsqueeze(1)

        return torch.cat(outputs, dim=1)

    @torch.no_grad()
    def greedy_decode(self, input_ids, input_lens, vocab: Vocabulary, max_len=None):
        self.eval()
        if max_len is None:
            max_len = self.config.max_target_len

        B = input_ids.size(0)
        enc_out, dec_hidden, enc_mask = self.encode(input_ids, input_lens)

        sos_id = vocab.word2idx[self.config.SOS_TOKEN]
        eos_id = vocab.word2idx[self.config.EOS_TOKEN]

        dec_in = torch.full((B, 1), sos_id, dtype=torch.long, device=input_ids.device)

        decoded = [[] for _ in range(B)]
        finished = [False] * B

        for _ in range(max_len - 1):
            logits, dec_hidden, _ = self.decoder(dec_in, dec_hidden, enc_out, enc_mask)
            nxt = logits.argmax(dim=1)

            for i in range(B):
                if not finished[i]:
                    tid = int(nxt[i].item())
                    if tid == eos_id:
                        finished[i] = True
                    min_len = 3
                    if tid == eos_id and len(decoded[i]) < min_len:
                        continue
                    else:
                        decoded[i].append(tid)

            dec_in = nxt.unsqueeze(1)
            if all(finished):
                break

        return [vocab.decode(seq) for seq in decoded]


# ============================================================
# METRICS
# ============================================================
def normalize_answer(s: str):
    return " ".join(simple_tokenize(s))

def exact_match(pred, truth):
    return int(normalize_answer(pred) == normalize_answer(truth))

def f1_score(pred, truth):
    pred_tokens = normalize_answer(pred).split()
    truth_tokens = normalize_answer(truth).split()

    if not pred_tokens or not truth_tokens:
        return int(pred_tokens == truth_tokens)

    common = Counter(pred_tokens) & Counter(truth_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0

    precision = num_same / len(pred_tokens)
    recall = num_same / len(truth_tokens)
    return (2 * precision * recall) / (precision + recall)

def ngram_counts(tokens, n):
    return Counter(tuple(tokens[i:i+n]) for i in range(len(tokens) - n + 1))

def bleu_score(pred, truth, max_n=4, smooth=1e-9):
    pred_tokens = normalize_answer(pred).split()
    truth_tokens = normalize_answer(truth).split()

    if len(pred_tokens) == 0:
        return 0.0

    precisions = []
    for n in range(1, max_n + 1):
        pred_ngrams = ngram_counts(pred_tokens, n)
        truth_ngrams = ngram_counts(truth_tokens, n)

        overlap = sum((pred_ngrams & truth_ngrams).values())
        total = max(sum(pred_ngrams.values()), 1)
        precisions.append((overlap + smooth) / (total + smooth))

    pred_len = len(pred_tokens)
    truth_len = len(truth_tokens)
    bp = 1.0 if pred_len > truth_len else math.exp(1 - truth_len / max(pred_len, 1))

    score = bp * math.exp(sum(math.log(p) for p in precisions) / max_n)
    return score

def rouge_n(pred, truth, n=1):
    pred_tokens = normalize_answer(pred).split()
    truth_tokens = normalize_answer(truth).split()

    if len(pred_tokens) < n or len(truth_tokens) < n:
        return 0.0

    pred_ngrams = ngram_counts(pred_tokens, n)
    truth_ngrams = ngram_counts(truth_tokens, n)

    overlap = sum((pred_ngrams & truth_ngrams).values())
    total = max(sum(truth_ngrams.values()), 1)
    return overlap / total

def rouge_l(pred, truth):
    pred_tokens = normalize_answer(pred).split()
    truth_tokens = normalize_answer(truth).split()

    dp = [[0]*(len(truth_tokens)+1) for _ in range(len(pred_tokens)+1)]
    for i in range(1, len(pred_tokens)+1):
        for j in range(1, len(truth_tokens)+1):
            if pred_tokens[i-1] == truth_tokens[j-1]:
                dp[i][j] = dp[i-1][j-1] + 1
            else:
                dp[i][j] = max(dp[i-1][j], dp[i][j-1])

    lcs = dp[-1][-1]
    return lcs / max(len(truth_tokens), 1)


# ============================================================
# TRAINER
# ============================================================
class Trainer:
    def __init__(self, model, config: Config, vocab: Vocabulary):
        self.model = model
        self.cfg = config
        self.vocab = vocab

        self.optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)

        pad_id = vocab.word2idx[config.PAD_TOKEN]
        self.criterion = nn.CrossEntropyLoss(
            ignore_index=pad_id,
            label_smoothing=config.label_smoothing
        )

        self.scaler = torch.amp.GradScaler("cuda") if (config.use_amp and config.device.type == "cuda") else None

    def train_epoch(self, loader, epoch):
        self.model.train()
        total_loss = 0.0

        # teacher forcing schedule
        tfr = max(0.15, 1.0 - epoch * 0.12)
        print(f"[Epoch {epoch+1}] Teacher forcing = {tfr:.2f}")

        for batch in tqdm(loader, desc="Training"):
            input_ids = batch["input_ids"].to(self.cfg.device)
            target_ids = batch["target_ids"].to(self.cfg.device)
            input_lens = batch["input_lens"].to(self.cfg.device)

            self.optimizer.zero_grad(set_to_none=True)

            if self.scaler is not None:
                with torch.amp.autocast("cuda"):
                    outputs = self.model(input_ids, input_lens, target_ids, tfr)
                    loss = self.criterion(
                        outputs.reshape(-1, outputs.size(-1)),
                        target_ids[:, 1:].reshape(-1)
                    )
                self.scaler.scale(loss).backward()
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.grad_clip)
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                outputs = self.model(input_ids, input_lens, target_ids, tfr)
                loss = self.criterion(
                    outputs.reshape(-1, outputs.size(-1)),
                    target_ids[:, 1:].reshape(-1)
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.grad_clip)
                self.optimizer.step()

            total_loss += float(loss.item())

        return total_loss / max(len(loader), 1)

    @torch.no_grad()
    def evaluate(self, loader):
        self.model.eval()

        ems, f1s = [], []
        bleus = []
        r1s, r2s, rls = [], [], []

        for batch in tqdm(loader, desc="Evaluating"):
            input_ids = batch["input_ids"].to(self.cfg.device)
            input_lens = batch["input_lens"].to(self.cfg.device)
            truths = batch["answers"]

            preds = self.model.greedy_decode(input_ids, input_lens, self.vocab)

            for p, t in zip(preds, truths):
                ems.append(exact_match(p, t))
                f1s.append(f1_score(p, t))
                bleus.append(bleu_score(p, t))
                r1s.append(rouge_n(p, t, n=1))
                r2s.append(rouge_n(p, t, n=2))
                rls.append(rouge_l(p, t))

        return {
            "EM": float(np.mean(ems) * 100),
            "F1": float(np.mean(f1s) * 100),
            "BLEU4": float(np.mean(bleus) * 100),
            "ROUGE1": float(np.mean(r1s) * 100),
            "ROUGE2": float(np.mean(r2s) * 100),
            "ROUGEL": float(np.mean(rls) * 100),
        }


# ============================================================
# MAIN
# ============================================================
def main():
    from functools import partial

    def collate_with_cfg_vocab(batch, cfg, vocab):
        return collate_fn(batch, cfg, vocab)

    cfg = Config()
    print("Device:", cfg.device)

    from datasets import load_dataset
    ds = load_dataset("rajpurkar/squad")

    train_size = len(ds["train"]) if cfg.train_size == -1 else cfg.train_size
    val_size = len(ds["validation"]) if cfg.val_size == -1 else cfg.val_size

    train_data = ds["train"].shuffle(seed=42).select(range(train_size))
    val_data = ds["validation"].shuffle(seed=42).select(range(val_size))
    test_data = ds["validation"].shuffle(seed=7).select(range(cfg.test_size))

    # Build vocab
    texts = []
    for x in train_data:
        texts.append(x["context"])
        texts.append(x["question"])
        texts.append(x["answers"]["text"][0])

    vocab = Vocabulary(cfg).build_from_texts(texts)
    vocab.save(cfg.vocab_path)
    print("Vocab size:", len(vocab.word2idx))

    train_ds = SQuADDataset(train_data, vocab, cfg)
    val_ds = SQuADDataset(val_data, vocab, cfg)
    test_ds = SQuADDataset(test_data, vocab, cfg)

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        collate_fn=partial(collate_fn, config=cfg, vocab=vocab),
        num_workers=2,
        pin_memory=True
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        collate_fn=partial(collate_fn, config=cfg, vocab=vocab),
        num_workers=2,
        pin_memory=True
    )

    test_loader = DataLoader(
        test_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        collate_fn=partial(collate_fn, config=cfg, vocab=vocab),
        num_workers=2,
        pin_memory=True
    )


    model = Seq2SeqQA_GRU(cfg, vocab_size=len(vocab.word2idx)).to(cfg.device)
    trainer = Trainer(model, cfg, vocab)

    best_f1 = -1.0
    early_stopping_counter = 0
    history = []

    for epoch in range(cfg.epochs):
        print(f"\n===== Epoch {epoch+1}/{cfg.epochs} =====")
        train_loss = trainer.train_epoch(train_loader, epoch)
        val_metrics = trainer.evaluate(val_loader)

        print(f"Train Loss: {train_loss:.4f}")
        print("VAL:", val_metrics)

        history.append({"epoch": epoch+1, "train_loss": train_loss, **val_metrics})

        # Save checkpoint every epoch
        epoch_checkpoint_path = cfg.models_dir / f"gru_seq2seq_epoch_{epoch+1}_{cfg.run_name}.pt"
        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "config": cfg.__dict__,
                "epoch": epoch+1,
                "train_loss": train_loss,
                "val_metrics": val_metrics,
            },
            epoch_checkpoint_path
        )
        print(f"[SAVED] Epoch checkpoint -> {epoch_checkpoint_path}")

        # Early stopping based on F1
        if val_metrics["F1"] > best_f1:
            best_f1 = val_metrics["F1"]
            early_stopping_counter = 0

            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "config": cfg.__dict__,
                    "best_val_f1": best_f1,
                    "epoch": epoch+1,
                },
                cfg.model_path
            )
            print(f"[SAVED] Best model -> {cfg.model_path}")
        else:
            early_stopping_counter += 1
            print(f"[Early Stopping] No improvement: {early_stopping_counter}/{cfg.early_stopping_patience}")

            if early_stopping_counter >= cfg.early_stopping_patience:
                print(f"\n[EARLY STOPPING] Stop at epoch {epoch+1}. Best F1: {best_f1:.4f}")
                break

    # Test best model
    print("\nLoading best model for TEST...")
    ckpt = torch.load(cfg.model_path, map_location=cfg.device)
    model.load_state_dict(ckpt["model_state_dict"])

    test_metrics = trainer.evaluate(test_loader)
    print("\nTEST:", test_metrics)

    results = {
        "val_history": history,
        "test_metrics": test_metrics,
        "model_path": str(cfg.model_path),
        "vocab_path": str(cfg.vocab_path),
    }

    with open(cfg.results_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(f"\nSaved results -> {cfg.results_path}")
    print("Done.")


if __name__ == "__main__":
    main()
