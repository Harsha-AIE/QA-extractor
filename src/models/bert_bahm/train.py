import os
import gc
import collections
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import AdamW
from transformers import (
    BertTokenizerFast,
    BertModel,
    get_linear_schedule_with_warmup
)
from datasets import load_dataset
import evaluate
from tqdm import tqdm

# =====================================================
# 1. CONFIGURATION
# =====================================================
MODEL_NAME = "bert-base-uncased"
MAX_LEN = 384
DOC_STRIDE = 128

BATCH_SIZE = 4
GRAD_ACCUM_STEPS = 8
LR = 3e-5
HIDDEN = 128
MAX_STEPS = 50000
WARMUP_RATIO = 0.1

N_BEST_SIZE = 20
MAX_ANSWER_LEN = 30

CHECKPOINT_DIR = "BERT"
EPOCH_CKPT_DIR = os.path.join(CHECKPOINT_DIR, "epochs")
os.makedirs(EPOCH_CKPT_DIR, exist_ok=True)

PATIENCE = 3        # early stopping patience
MIN_DELTA = 0.0

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
if DEVICE == "cuda":
    torch.backends.cudnn.benchmark = True

print(f"Device: {DEVICE}")

# =====================================================
# 2. LOAD DATA
# =====================================================
raw_datasets = load_dataset("rajpurkar/squad")
tokenizer = BertTokenizerFast.from_pretrained(MODEL_NAME)

# =====================================================
# 3. TRAIN PREPROCESSING
# =====================================================
def prepare_train_features(examples):
    tokenized = tokenizer(
        examples["question"],
        examples["context"],
        truncation="only_second",
        max_length=MAX_LEN,
        stride=DOC_STRIDE,
        return_overflowing_tokens=True,
        return_offsets_mapping=True,
        return_token_type_ids=True,
        padding="max_length",
    )

    sample_mapping = tokenized.pop("overflow_to_sample_mapping")
    offsets = tokenized.pop("offset_mapping")

    start_positions = []
    end_positions = []

    for i, offset in enumerate(offsets):
        input_ids = tokenized["input_ids"][i]
        sequence_ids = tokenized.sequence_ids(i)
        cls_index = input_ids.index(tokenizer.cls_token_id)

        sample_idx = sample_mapping[i]
        answers = examples["answers"][sample_idx]

        if len(answers["answer_start"]) == 0:
            start_positions.append(cls_index)
            end_positions.append(cls_index)
            continue

        start_char = answers["answer_start"][0]
        end_char = start_char + len(answers["text"][0])

        # Find context token span
        token_start = 0
        while token_start < len(sequence_ids) and sequence_ids[token_start] != 1:
            token_start += 1

        token_end = len(input_ids) - 1
        while token_end >= 0 and sequence_ids[token_end] != 1:
            token_end -= 1

        # If answer not fully inside the span
        if (
            token_start >= len(offset)
            or token_end < 0
            or offset[token_start][0] > start_char
            or offset[token_end][1] < end_char
        ):
            start_positions.append(cls_index)
            end_positions.append(cls_index)
        else:
            while (
                token_start < len(offset)
                and offset[token_start][0] <= start_char
            ):
                token_start += 1

            while (
                token_end >= 0
                and offset[token_end][1] >= end_char
            ):
                token_end -= 1

            if token_start - 1 < 0 or token_end + 1 >= len(offset):
                start_positions.append(cls_index)
                end_positions.append(cls_index)
            else:
                start_positions.append(token_start - 1)
                end_positions.append(token_end + 1)

    tokenized["start_positions"] = start_positions
    tokenized["end_positions"] = end_positions
    return tokenized

# =====================================================
# 4. VALIDATION PREPROCESSING
# =====================================================
def prepare_validation_features(examples):
    tokenized = tokenizer(
        examples["question"],
        examples["context"],
        truncation="only_second",
        max_length=MAX_LEN,
        stride=DOC_STRIDE,
        return_overflowing_tokens=True,
        return_offsets_mapping=True,
        return_token_type_ids=True,
        padding="max_length",
    )

    sample_mapping = tokenized.pop("overflow_to_sample_mapping")
    tokenized["example_id"] = [
        examples["id"][idx] for idx in sample_mapping
    ]

    tokenized["offset_mapping"] = tokenized.pop("offset_mapping")
    return tokenized

print("Processing datasets...")

train_ds = raw_datasets["train"].map(
    prepare_train_features,
    batched=True,
    remove_columns=raw_datasets["train"].column_names,
    load_from_cache_file=False,
)

train_ds.set_format(
    type="torch",
    columns=["input_ids", "attention_mask", "token_type_ids",
             "start_positions", "end_positions"]
)

val_ds = raw_datasets["validation"].map(
    prepare_validation_features,
    batched=True,
    remove_columns=raw_datasets["validation"].column_names,
    load_from_cache_file=False,
)

train_loader = DataLoader(
    train_ds,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0,
    pin_memory=True
)

# =====================================================
# 5. BAHADANAU SELF-ATTENTION
# =====================================================
class BahdanauAttention(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.W = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.U = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.v = nn.Linear(hidden_dim, 1, bias=False)

    def forward(self, values, mask):
        """
        values: (B, L, H)
        mask:   (B, L)
        """
        score = self.v(
            torch.tanh(self.W(values) + self.U(values))
        ).squeeze(-1)  # (B, L)

        # ---- FP16-safe masking ----
        min_val = torch.finfo(score.dtype).min
        score = score.masked_fill(mask == 0, min_val)

        attn_weights = torch.softmax(score, dim=1)

        context = torch.bmm(
            attn_weights.unsqueeze(1),
            values
        ).squeeze(1)

        return context.unsqueeze(1).expand_as(values)

# =====================================================
# 6. MODEL
# =====================================================q2o0[=p]
class BertBiGRU_QA(nn.Module):
    def __init__(self):
        super().__init__()
        self.bert = BertModel.from_pretrained(MODEL_NAME)
        self.attention = BahdanauAttention(768)
        self.bigru = nn.GRU(768, HIDDEN, batch_first=True, bidirectional=True)
        self.start_fc = nn.Linear(2 * HIDDEN, 1)
        self.end_fc = nn.Linear(2 * HIDDEN, 1)

    def forward(self, input_ids, attention_mask, token_type_ids):
        enc = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids
        ).last_hidden_state

        attn = self.attention(enc, attention_mask)
        x, _ = self.bigru(enc + attn)

        return self.start_fc(x).squeeze(-1), self.end_fc(x).squeeze(-1)

# =====================================================
# 7. EVALUATION
# =====================================================
def compute_metrics(model):
    model.eval()
    metric = evaluate.load("squad")

    def collate(batch):
        return {
            "input_ids": torch.tensor([x["input_ids"] for x in batch]),
            "attention_mask": torch.tensor([x["attention_mask"] for x in batch]),
            "token_type_ids": torch.tensor([x["token_type_ids"] for x in batch]),
            "offset_mapping": [x["offset_mapping"] for x in batch],
            "example_id": [x["example_id"] for x in batch],
        }

    loader = DataLoader(
        val_ds,
        batch_size=BATCH_SIZE,
        collate_fn=collate
    )

    features_per_example = collections.defaultdict(list)

    with torch.no_grad():
        for batch in tqdm(loader, desc="Evaluating", leave=False):
            start_logits, end_logits = model(
                batch["input_ids"].to(DEVICE),
                batch["attention_mask"].to(DEVICE),
                batch["token_type_ids"].to(DEVICE),
            )

            for i, ex_id in enumerate(batch["example_id"]):
                features_per_example[ex_id].append({
                    "start": start_logits[i].cpu().numpy(),
                    "end": end_logits[i].cpu().numpy(),
                    "offset": batch["offset_mapping"][i]
                })

    predictions = {}
    for ex in raw_datasets["validation"]:
        ex_id = ex["id"]
        context = ex["context"]

        best_score = -1e9
        best_text = ""

        for feat in features_per_example.get(ex_id, []):
            start_idxs = np.argsort(feat["start"])[-N_BEST_SIZE:]
            end_idxs = np.argsort(feat["end"])[-N_BEST_SIZE:]

            for s in start_idxs:
                for e in end_idxs:
                    if s > e or e - s + 1 > MAX_ANSWER_LEN:
                        continue
                    if feat["offset"][s] == (0, 0):
                        continue

                    score = feat["start"][s] + feat["end"][e]
                    if score > best_score:
                        best_score = score
                        best_text = context[
                            feat["offset"][s][0]:feat["offset"][e][1]
                        ]

        predictions[ex_id] = best_text

    return metric.compute(
        predictions=[{"id": k, "prediction_text": v} for k, v in predictions.items()],
        references=[{"id": ex["id"], "answers": ex["answers"]}
                    for ex in raw_datasets["validation"]],
    )


# =====================================================
# 8. RESUME CHECKPOINT
# =====================================================
def get_latest_checkpoint():
    ckpts = [f for f in os.listdir(EPOCH_CKPT_DIR) if f.startswith("epoch_")]
    if not ckpts:
        return None, 0
    ckpts.sort(key=lambda x: int(x.split("_")[1].split(".")[0]))
    last = ckpts[-1]
    return os.path.join(EPOCH_CKPT_DIR, last), int(last.split("_")[1].split(".")[0])

# =====================================================
# 9. TRAINING
# =====================================================
model = BertBiGRU_QA().to(DEVICE)
optimizer = AdamW(model.parameters(), lr=LR)
scheduler = get_linear_schedule_with_warmup(
    optimizer,
    int(WARMUP_RATIO * MAX_STEPS),
    MAX_STEPS
)
loss_fn = nn.CrossEntropyLoss()
scaler = torch.amp.GradScaler("cuda")

start_epoch, best_f1, epochs_no_improve = 0, 0.0, 0
ckpt, start_epoch = get_latest_checkpoint()

if ckpt:
    print(f"Resuming from {ckpt}")
    model.load_state_dict(torch.load(ckpt, map_location=DEVICE))

print("Training started")

for epoch in range(start_epoch, 100):
    model.train()
    bar = tqdm(train_loader, desc=f"Epoch {epoch+1}")

    for step, batch in enumerate(bar):
        with torch.amp.autocast("cuda"):
            s, e = model(
                batch["input_ids"].to(DEVICE),
                batch["attention_mask"].to(DEVICE),
                batch["token_type_ids"].to(DEVICE),
            )
            loss = (
                loss_fn(s, batch["start_positions"].to(DEVICE)) +
                loss_fn(e, batch["end_positions"].to(DEVICE))
            ) / (2 * GRAD_ACCUM_STEPS)

        scaler.scale(loss).backward()

        if (step + 1) % GRAD_ACCUM_STEPS == 0:
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            optimizer.zero_grad()
            bar.set_postfix(loss=loss.item() * GRAD_ACCUM_STEPS)

    print("Evaluating...")
    metrics = compute_metrics(model)
    f1 = metrics["f1"]
    print(f"Epoch {epoch+1} | EM={metrics['exact_match']:.2f} | F1={f1:.2f}")

    torch.save(model.state_dict(), f"{EPOCH_CKPT_DIR}/epoch_{epoch+1}.pt")

    if f1 > best_f1 + MIN_DELTA:
        best_f1 = f1
        epochs_no_improve = 0
        torch.save(model.state_dict(), f"{CHECKPOINT_DIR}/best_model.pt")
    else:
        epochs_no_improve += 1

    if epochs_no_improve >= PATIENCE:
        print("Early stopping triggered")
        break

torch.save(model.state_dict(), f"{CHECKPOINT_DIR}/bert_bigru_squad_final.pt")
print("Training complete")