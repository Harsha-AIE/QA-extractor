import torch
import evaluate
from datasets import load_dataset
from transformers import (
    T5Tokenizer,
    T5ForConditionalGeneration,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    DataCollatorForSeq2Seq
)

# -----------------------------
# Config (RTX 3050 SAFE)
# -----------------------------
MODEL_NAME = "t5-small"
MAX_INPUT_LEN = 384
MAX_OUTPUT_LEN = 64
BATCH_SIZE = 8          # fits 3050
EPOCHS = 5              # ~35–40 min total
LR = 3e-4

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# -----------------------------
# Load SQuAD
# -----------------------------
dataset = load_dataset("rajpurkar/squad")

train_data = dataset["train"].shuffle(seed=42).select(range(20000))
val_data   = dataset["validation"].shuffle(seed=42).select(range(2000))

# -----------------------------
# Tokenizer & Model
# -----------------------------
tokenizer = T5Tokenizer.from_pretrained(MODEL_NAME)
model = T5ForConditionalGeneration.from_pretrained(MODEL_NAME).to(DEVICE)

# -----------------------------
# Preprocessing
# -----------------------------
def preprocess(batch):
    inputs = [
        f"question: {q} context: {c}"
        for q, c in zip(batch["question"], batch["context"])
    ]
    targets = [a["text"][0] for a in batch["answers"]]

    model_inputs = tokenizer(
        inputs,
        max_length=MAX_INPUT_LEN,
        truncation=True,
        padding="max_length"
    )

    labels = tokenizer(
        targets,
        max_length=MAX_OUTPUT_LEN,
        truncation=True,
        padding="max_length"
    )

    model_inputs["labels"] = labels["input_ids"]
    return model_inputs

train_data = train_data.map(preprocess, batched=True, remove_columns=train_data.column_names)
val_data   = val_data.map(preprocess, batched=True, remove_columns=val_data.column_names)

# -----------------------------
# Metrics
# -----------------------------
bleu = evaluate.load("sacrebleu")
rouge = evaluate.load("rouge")

def compute_metrics(eval_preds):
    import numpy as np
    preds, labels = eval_preds
    
    # Replace -100 in the labels as we can't decode them
    labels = np.where(labels != -100, labels, tokenizer.pad_token_id)
    # Also replace -100 in predictions if present
    preds = np.where(preds != -100, preds, tokenizer.pad_token_id)
    
    # Decode predictions and labels
    preds = tokenizer.batch_decode(preds, skip_special_tokens=True)
    labels = tokenizer.batch_decode(labels, skip_special_tokens=True)

    bleu_score = bleu.compute(
        predictions=preds,
        references=[[l] for l in labels]
    )

    rouge_score = rouge.compute(
        predictions=preds,
        references=labels
    )

    return {
        "bleu": bleu_score["score"],
        "rougeL": rouge_score["rougeL"]
    }

# -----------------------------
# Training Arguments
# -----------------------------
training_args = Seq2SeqTrainingArguments(
    output_dir="./checkpoints",
    eval_strategy="epoch",          # ✅ FIXED
    save_strategy="epoch",
    save_total_limit=5,
    learning_rate=3e-4,
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    num_train_epochs=5,
    weight_decay=0.01,
    fp16=torch.cuda.is_available(),
    logging_steps=100,
    report_to="none",
    load_best_model_at_end=True,
    metric_for_best_model="rougeL",
    greater_is_better=True,
    predict_with_generate=True      # ✅ IMPORTANT for BLEU/ROUGE
)


# -----------------------------
# Trainer
# -----------------------------
trainer = Seq2SeqTrainer(
    model=model,
    args=training_args,
    train_dataset=train_data,
    eval_dataset=val_data,
    tokenizer=tokenizer,
    data_collator=DataCollatorForSeq2Seq(tokenizer, model),
    compute_metrics=compute_metrics
)

# -----------------------------
# Train
# -----------------------------
trainer.train()

# -----------------------------
# Save Final Model (.pt)
# -----------------------------
torch.save(model.state_dict(), "t5_squad_final.pt")
tokenizer.save_pretrained("t5_squad_final")
print("Model and tokenizer saved to t5_squad_final.pt and t5_squad_final/")