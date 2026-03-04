## Brief Explanation of the **Training Process (BiGRU Span-based QA)**

The model is trained for **extractive question answering** using the **SQuAD dataset**, where the goal is to predict the **start and end positions of the answer inside the context passage**.

### 1. Dataset Preparation

Each training sample contains:

* **Context** – paragraph containing the answer
* **Question** – query about the context
* **Answer span** – start and end token indices in the context

Example:

```
Context: Machine learning is a subset of artificial intelligence.
Question: What is machine learning?
Answer: a subset of artificial intelligence
Start = token index of "a"
End = token index of "intelligence"
```

---

### 2. Text Tokenization

During training:

1. Context and question are **lower-cased and tokenized**
2. Tokens are converted to **numerical IDs using word2idx vocabulary**
3. Sequences are padded or truncated to a fixed length

This produces:

```
context_ids → tensor
question_ids → tensor
```

---

### 3. Encoding with BiGRU

Two encoders are used:

**Context Encoder**

```
Embedding → BiGRU → Context Feature Matrix
```

**Question Encoder**

```
Embedding → BiGRU → Question Feature Matrix
```

The **BiGRU (Bidirectional GRU)** captures dependencies in both directions of the text.

---

### 4. Question Representation

The question representation is obtained by:

```
Mean Pooling over question outputs
→ Linear layer (q_pool)
→ Question vector
```

This vector summarizes the question meaning.

---

### 5. Feature Fusion

The question vector is **expanded and concatenated with each context token feature**:

```
fusion = [context_feature | question_vector]
```

This allows each context token to understand the question.

---

### 6. Span Prediction

Two linear layers predict:

```
Start position logits
End position logits
```

For every context token:

```
start_fc → probability token is start
end_fc   → probability token is end
```

---

### 7. Loss Function

Training uses **Cross-Entropy Loss**:

```
Loss = CE(start_logits, true_start) 
     + CE(end_logits, true_end)
```

The model learns to place high probability on the correct answer span.

---

### 8. Optimization

During training:

1. **Forward pass** through the model
2. Compute **loss**
3. Perform **backpropagation**
4. Update weights using an optimizer (e.g., Adam)

This process repeats across multiple epochs.

---

### 9. Model Saving

After training:

* Best model weights are saved as **`.pt` file**
* Vocabulary is saved as **`.json`**

These files are later loaded by the **Streamlit inference app** for answering questions.

---

✅ **Training Goal**

The model learns to map:

```
(Context + Question)
        ↓
BiGRU Encoders
        ↓
Start & End Token Prediction
        ↓
Extract Answer Span
```

---

If you want, I can also give a **very small training architecture diagram (5 lines)** which is perfect for **PPT or poster presentations**.
## Architecture Diagram — **BiGRU Span-based Extractive QA**

```text
                ┌───────────────────────────────┐
                │        Streamlit UI           │
                │  - Context Input              │
                │  - Question Input             │
                │  - Max Answer Length          │
                └───────────────┬───────────────┘
                                │
                                ▼
                ┌───────────────────────────────┐
                │       Tokenization Layer      │
                │   lowercase + split tokens    │
                │   encode() → word2idx IDs     │
                └───────────────┬───────────────┘
                                │
                                ▼
                ┌────────────────────────────────────────┐
                │            BiGRU Encoder                │
                │                                         │
                │ Context Encoder      Question Encoder   │
                │  Embedding Layer       Embedding Layer  │
                │  BiGRU (bidirectional)  BiGRU           │
                │                                         │
                │ Output: Context Features & Question Vec │
                └───────────────┬─────────────────────────┘
                                │
                                ▼
                ┌────────────────────────────────────────┐
                │        Question Pooling Layer           │
                │     Mean Pool → Linear (q_pool)         │
                │     Creates Question Representation     │
                └───────────────┬─────────────────────────┘
                                │
                                ▼
                ┌────────────────────────────────────────┐
                │        Feature Fusion Layer             │
                │  Concatenate:                           │
                │  [Context Features | Question Vector]   │
                │  Dropout                                │
                └───────────────┬─────────────────────────┘
                                │
                                ▼
                ┌────────────────────────────────────────┐
                │         Span Prediction Head            │
                │                                         │
                │  Start FC Layer → Start Logits          │
                │  End FC Layer   → End Logits            │
                └───────────────┬─────────────────────────┘
                                │
                                ▼
                ┌────────────────────────────────────────┐
                │         Span Selection Algorithm        │
                │  Search best (start,end) pair using     │
                │  start_logits + end_logits              │
                │  within max_answer_len constraint       │
                └───────────────┬─────────────────────────┘
                                │
                                ▼
                ┌───────────────────────────────┐
                │        Answer Extraction       │
                │  context_tokens[start:end]     │
                └───────────────┬───────────────┘
                                │
                                ▼
                ┌───────────────────────────────┐
                │         Streamlit Output       │
                │  - Predicted Answer            │
                │  - Start/End Positions         │
                │  - Confidence Score            │
                │  - Highlighted Context         │
                └───────────────────────────────┘
```

