"""
Streamlit Inference App
Span-based Extractive QA using BiGRU
Compatible with saved .pt and vocab .json from training
"""

import streamlit as st
import torch
import torch.nn as nn
import json
from pathlib import Path

# ======================================================
# PAGE CONFIG
# ======================================================
st.set_page_config(page_title="BiGRU Span QA", layout="wide")
st.title("🤖 BiGRU Span-based QA (SQuAD)")
st.markdown("Ask a question about a context and get the extracted answer span.")

# ======================================================
# TOKENIZER (MUST MATCH TRAINING)
# ======================================================
def tokenize(text: str):
    return text.lower().split()

def encode(text, word2idx, max_len):
    tokens = tokenize(text)[:max_len]
    ids = [word2idx.get(t, word2idx["<UNK>"]) for t in tokens]
    return ids, tokens

# ======================================================
# MODEL DEFINITIONS (EXACT COPY FROM TRAINING)
# ======================================================
class BiGRUEncoder(nn.Module):
    def __init__(self, vocab_size, emb_dim, hidden_size, num_layers, dropout):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        self.dropout = nn.Dropout(dropout)
        self.bigru = nn.GRU(
            emb_dim,
            hidden_size,
            num_layers=num_layers,
            bidirectional=True,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0
        )

    def forward(self, x):
        emb = self.dropout(self.embedding(x))
        out, _ = self.bigru(emb)
        return out


class SpanPredictor(nn.Module):
    def __init__(self, vocab_size, emb_dim, hidden_size, num_layers, dropout):
        super().__init__()
        self.context_encoder = BiGRUEncoder(vocab_size, emb_dim, hidden_size, num_layers, dropout)
        self.question_encoder = BiGRUEncoder(vocab_size, emb_dim, hidden_size, num_layers, dropout)

        enc_dim = hidden_size * 2
        self.q_pool = nn.Linear(enc_dim, enc_dim)
        self.start_fc = nn.Linear(enc_dim * 2, 1)
        self.end_fc = nn.Linear(enc_dim * 2, 1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, context_ids, question_ids):
        c_out = self.context_encoder(context_ids)
        q_out = self.question_encoder(question_ids)

        q_vec = torch.tanh(self.q_pool(q_out.mean(dim=1)))
        q_expand = q_vec.unsqueeze(1).expand(-1, c_out.size(1), -1)

        fusion = torch.cat([c_out, q_expand], dim=-1)
        fusion = self.dropout(fusion)

        start_logits = self.start_fc(fusion).squeeze(-1)
        end_logits = self.end_fc(fusion).squeeze(-1)

        return start_logits, end_logits

# ======================================================
# LOAD MODEL + VOCAB
# ======================================================
@st.cache_resource
def load_model_and_vocab(model_path, vocab_path, device):
    with open(vocab_path, "r", encoding="utf-8") as f:
        vocab = json.load(f)

    word2idx = vocab["word2idx"]

    checkpoint = torch.load(model_path, map_location=device)
    cfg = checkpoint["config"]

    model = SpanPredictor(
        vocab_size=len(word2idx),
        emb_dim=cfg["embedding_dim"],
        hidden_size=cfg["hidden_size"],
        num_layers=cfg["num_layers"],
        dropout=0.0
    ).to(device)

    model.load_state_dict(checkpoint["model"])
    model.eval()

    return model, word2idx, cfg

# ======================================================
# SIDEBAR – MODEL SELECTION
# ======================================================
st.sidebar.header("⚙️ Model")

output_dir = Path("output")
model_files = sorted(output_dir.glob("span_bigru_squad_best_*.pt"), reverse=True)
vocab_files = sorted(output_dir.glob("span_bigru_vocab_*.json"), reverse=True)

if not model_files or not vocab_files:
    st.error("❌ Model or vocab not found in output/")
    st.stop()

model_path = model_files[0]
vocab_path = vocab_files[0]

device = "cuda" if torch.cuda.is_available() else "cpu"
st.sidebar.info(f"Device: {device.upper()}")

model, word2idx, cfg = load_model_and_vocab(model_path, vocab_path, device)

st.sidebar.success("Model loaded successfully")

# ======================================================
# INPUT UI
# ======================================================
col1, col2 = st.columns(2)

with col1:
    st.subheader("📄 Context")
    context = st.text_area(
        "Paste context",
        height=180,
        value="Machine learning is a subset of artificial intelligence that enables systems to learn from data without being explicitly programmed."
    )

with col2:
    st.subheader("❓ Question")
    question = st.text_area(
        "Ask a question",
        height=180,
        value="What is machine learning?"
    )

max_answer_len = st.slider("Max answer length", 5, 60, 40)

# ======================================================
# INFERENCE
# ======================================================
if st.button("🔍 Get Answer", use_container_width=True):
    if not context.strip() or not question.strip():
        st.error("Please enter both context and question")
    else:
        with st.spinner("Running inference..."):
            # Encode
            context_ids, context_tokens = encode(context, word2idx, cfg["max_input_len"])
            question_ids, _ = encode(question, word2idx, 64)

            context_tensor = torch.tensor([context_ids], device=device)
            question_tensor = torch.tensor([question_ids], device=device)

            with torch.no_grad():
                start_logits, end_logits = model(context_tensor, question_tensor)

            # Decode best span
            start_logits = start_logits[0]
            end_logits = end_logits[0]

            best_score = -1e9
            best_s, best_e = 0, 0

            for s in range(len(context_tokens)):
                for e in range(s, min(len(context_tokens), s + max_answer_len)):
                    score = start_logits[s] + end_logits[e]
                    if score > best_score:
                        best_score = score
                        best_s, best_e = s, e

            answer = " ".join(context_tokens[best_s:best_e + 1])
            confidence = torch.softmax(start_logits, dim=0)[best_s].item()

        # ======================================================
        # OUTPUT
        # ======================================================
        st.markdown("---")
        st.subheader("✅ Predicted Answer")

        c1, c2, c3 = st.columns(3)
        c1.metric("Start", best_s)
        c2.metric("End", best_e)
        c3.metric("Confidence", f"{confidence:.2%}")

        st.text_area("Answer", answer, height=80)

        # Highlighted context
        st.markdown("### 🎯 Context Highlighting")
        before = " ".join(context_tokens[:best_s])
        mid = " ".join(context_tokens[best_s:best_e + 1])
        after = " ".join(context_tokens[best_e + 1:])

        st.markdown(f"{before} **{mid}** {after}")

# ======================================================
# FOOTER
# ======================================================
st.markdown("---")
st.markdown("""
**Model:** BiGRU Encoder + Span Prediction Head  
**Task:** Extractive Question Answering (SQuAD 1.1)  
**Output:** Start & End token positions
""")
