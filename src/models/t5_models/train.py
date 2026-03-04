import torch
from datasets import load_dataset
from transformers import (
    T5Tokenizer,
    T5ForConditionalGeneration,
    DataCollatorForSeq2Seq,
    Trainer,
    TrainingArguments
)

# -----------------------------
# Config
# -----------------------------
MODEL_NAME = "t5-small"
MAX_INPUT_LEN = 512
MAX_OUTPUT_LEN = 64

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# -----------------------------
# Load dataset
# -----------------------------
dataset = load_dataset("rajpurkar/squad")

train_data = dataset["train"].shuffle(seed=42).select(range(20000))
val_data   = dataset["validation"].shuffle(seed=42).select(range(1000))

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
# Training Arguments
# -----------------------------
training_args = TrainingArguments(
    output_dir="./t5_qa",
    eval_strategy="epoch",
    learning_rate=3e-4,
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    num_train_epochs=3,
    weight_decay=0.01,
    save_total_limit=1,
    fp16=torch.cuda.is_available(),
    logging_steps=100,
    report_to="none"
)

# -----------------------------
# Trainer
# -----------------------------
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_data,
    eval_dataset=val_data,
    tokenizer=tokenizer,
    data_collator=DataCollatorForSeq2Seq(tokenizer, model)
)

# -----------------------------
# Train
# -----------------------------
trainer.train()

# -----------------------------
# Save model
# -----------------------------
trainer.save_model("t5_qa_model")
tokenizer.save_pretrained("t5_qa_model")
