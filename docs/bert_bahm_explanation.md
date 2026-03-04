Below is a **concise explanation of the training code and the Streamlit app separately**, focusing on **purpose, main logic, and how functions interact**, followed by **simple architecture diagrams**.

---

# 1. Training Code Explanation (BERT + Attention + BiGRU)

## Purpose

This script trains an **extractive Question Answering model** using the **SQuAD dataset**.

Model components:

* **BERT encoder** → contextual text representation
* **Bahdanau self-attention** → highlights important tokens
* **BiGRU layer** → captures sequential relationships
* **Linear layers** → predict start and end positions of the answer span

The model learns:

```text
(context + question) → start_token, end_token
```

---

## Main Training Workflow

### 1. Configuration

Defines hyperparameters controlling training.

Example:

```
MAX_LEN = 384
BATCH_SIZE = 4
GRAD_ACCUM_STEPS = 8
LR = 3e-5
MAX_STEPS = 50000
```

Gradient accumulation increases the **effective batch size** without exceeding GPU memory.

---

### 2. Dataset Loading

The **SQuAD dataset** is loaded.

Each sample contains:

```
question
context
answer_text
answer_start
```

---

### 3. Tokenization and Feature Creation

Function: `prepare_train_features()`

Purpose:
Convert text into BERT-compatible inputs.

Steps:

1. Tokenize **question + context**
2. Apply **sliding window (`DOC_STRIDE`)** for long contexts
3. Map **answer characters → token positions**

Output features:

```
input_ids
attention_mask
token_type_ids
start_positions
end_positions
```

---

### 4. Model Architecture

Class: `BertBiGRU_QA`

Pipeline:

1. **BERT Encoder**

```
Input tokens → contextual embeddings (768-d)
```

2. **Bahdanau Self-Attention**

Computes attention weights to emphasize relevant tokens.

3. **BiGRU**

Processes token sequence in **both directions**.

4. **Span Prediction**

Two linear layers produce:

```
start_logits
end_logits
```

---

### 5. Training Loop

For each batch:

1. Forward pass through model
2. Compute loss:

```
loss = CE(start_logits, start_position)
     + CE(end_logits, end_position)
```

3. Backpropagation
4. Gradient clipping
5. Optimizer update (AdamW)
6. Learning rate scheduling

Mixed precision (`torch.amp`) speeds up GPU training.

---

### 6. Evaluation

Function: `compute_metrics()`

Uses official **SQuAD evaluation metric**.

Steps:

1. Predict start/end logits
2. Select best span using top candidate scores
3. Extract answer text
4. Compute metrics:

```
Exact Match (EM)
F1 score
```

---

### 7. Checkpointing and Early Stopping

Features included:

* Save checkpoint each epoch

```
BERT/epochs/epoch_X.pt
```

* Save best model

```
BERT/best_model.pt
```

* Stop training if validation **F1 does not improve** after several epochs.

---

# Training Architecture Diagram

```
SQuAD Dataset
     │
     ▼
BERT Tokenizer
(question + context)
     │
     ▼
Input Tensors
(input_ids, mask, token_type_ids)
     │
     ▼
BERT Encoder
(Self-Attention Transformer)
     │
     ▼
Token Embeddings (768)
     │
     ▼
Bahdanau Attention
(weighted token importance)
     │
     ▼
BiGRU Layer
(bidirectional sequence modeling)
     │
     ▼
Linear Layers
start_fc        end_fc
     │             │
     ▼             ▼
Start Logits    End Logits
     │             │
     └── Span Selection ──┘
             │
             ▼
Cross-Entropy Loss
             │
             ▼
Backpropagation
```

---

# 2. Streamlit Application Explanation

## Purpose

The Streamlit app provides a **web interface for the trained QA model**.

Users can:

* Input **context**
* Ask **questions**
* Get **predicted answers**
* Evaluate using **EM, F1, BLEU, ROUGE**

---

## Main Components

### 1. Model Loading

Function: `load_model()`

Steps:

1. Load tokenizer
2. Load trained model weights
3. Move model to GPU/CPU
4. Cache model to avoid reloading

---

### 2. Answer Prediction

Function: `answer_question(context, question)`

Process:

1. Tokenize question + context
2. Run model forward pass
3. Get:

```
start_logits
end_logits
```

4. Search best span using top scores
5. Extract answer from context.

---

### 3. Evaluation Metrics

If a reference answer is provided, the app computes:

| Metric | Purpose                 |
| ------ | ----------------------- |
| EM     | Exact match             |
| F1     | Token overlap           |
| BLEU   | n-gram similarity       |
| ROUGE  | recall-based similarity |
| Loss   | Cross-entropy           |

---

### 4. User Interface

The interface contains:

Inputs:

```
Context
Question
Reference answer (optional)
```

Buttons:

```
Generate Answer
Load SQuAD Example
Random Example
```

Output:

```
Predicted answer
Metric scores
Loss value
```

---

# Streamlit Inference Architecture

```
User Input (Streamlit UI)
      │
      ▼
Context + Question
      │
      ▼
BERT Tokenizer
      │
      ▼
Input Tensors
      │
      ▼
BERT Encoder
(Self-Attention)
      │
      ▼
Bahdanau Attention
      │
      ▼
BiGRU Layer
      │
      ▼
Linear Layers
(start_fc / end_fc)
      │
      ▼
Start & End Logits
      │
      ▼
Span Search Algorithm
(top start + end positions)
      │
      ▼
Extract Answer from Context
      │
      ▼
Streamlit Output
Answer + Metrics
```

---

# Overall System Workflow

```
TRAINING
SQuAD → Tokenization → BERT → Attention → BiGRU → Span Prediction → Loss → Model Saved

INFERENCE
User Input → Tokenization → BERT → Attention → BiGRU → Span Selection → Answer Display
```

---

If you want, I can also give a **clean comparison architecture diagram of all four QA systems you built**:

1. **BiGRU Span QA**
2. **GRU Seq2Seq QA**
3. **T5 QA**
4. **BERT + Attention + BiGRU QA**

This is very useful for **project presentations or viva explanations.**
