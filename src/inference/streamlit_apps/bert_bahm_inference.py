import torch
import torch.nn as nn
import streamlit as st
from transformers import BertTokenizerFast, BertModel
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from rouge_score import rouge_scorer
from collections import Counter
import string
import re
from datasets import load_dataset
import random
import numpy as np

# -----------------------------
# Page Config
# -----------------------------
st.set_page_config(
    page_title="BERT BiGRU SQuAD QA System",
    page_icon="O",
    layout="wide"
)

st.title("Question Answering System (BERT + BiGRU)")
st.markdown("Fine-tuned on **SQuAD**")
# -----------------------------
# Bahdanau Self-Attention
# -----------------------------
class BahdanauAttention(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.W = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.U = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.v = nn.Linear(hidden_dim, 1, bias=False)

    def forward(self, values, mask):
        score = self.v(
            torch.tanh(self.W(values) + self.U(values))
        ).squeeze(-1)

        score = score.masked_fill(mask == 0, -1e9)
        attn_weights = torch.softmax(score, dim=1)

        context = torch.bmm(
            attn_weights.unsqueeze(1),
            values
        ).squeeze(1)

        context = context.unsqueeze(1).expand_as(values)
        return context
# -----------------------------
# BERT + Bahdanau + BiGRU Model
# -----------------------------
class BertBiGRU_QA(nn.Module):
    def __init__(self, model_name="bert-base-uncased", hidden=128):
        super().__init__()

        self.bert = BertModel.from_pretrained(model_name)
        self.attention = BahdanauAttention(hidden_dim=768)

        self.bigru = nn.GRU(
            input_size=768,
            hidden_size=hidden,
            batch_first=True,
            bidirectional=True
        )

        self.start_fc = nn.Linear(2 * hidden, 1)
        self.end_fc = nn.Linear(2 * hidden, 1)

    def forward(self, input_ids, attention_mask, token_type_ids):
        encoder_out = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids
        ).last_hidden_state

        attn_context = self.attention(encoder_out, attention_mask)
        x = encoder_out + attn_context

        x, _ = self.bigru(x)

        return (
            self.start_fc(x).squeeze(-1),
            self.end_fc(x).squeeze(-1)
        )

# -----------------------------
# Load Model (Cached)
# -----------------------------
@st.cache_resource
def load_model():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_name = "bert-base-uncased"
    max_len = 384

    tokenizer = BertTokenizerFast.from_pretrained(model_name)

    model = BertBiGRU_QA(model_name=model_name, hidden=128)
    state_dict = torch.load("BERT\best_model.pt", map_location=device, weights_only=False)
    model.load_state_dict(state_dict, strict=False)
    model.to(device)
    model.eval()
    
    return tokenizer, model, device, max_len

tokenizer, model, device, MAX_LEN = load_model()
N_BEST_SIZE = 20
MAX_ANSWER_LEN = 30

# -----------------------------
# Load SQuAD Dataset (Cached)
# -----------------------------
@st.cache_resource
def load_squad_data():
    return load_dataset("rajpurkar/squad", split="validation")

squad_dataset = load_squad_data()

# -----------------------------
# QA + Evaluation Functions
# -----------------------------
def answer_question(context, question):
    """Extract answer from context using BERT BiGRU model"""
    inputs = tokenizer(
        question,
        context,
        truncation="only_second",
        max_length=MAX_LEN,
        stride=128,
        return_overflowing_tokens=True,
        return_offsets_mapping=True,
        return_token_type_ids=True,
        padding="max_length",
        return_tensors="pt"
    )
    
    offset_mapping = inputs.pop("offset_mapping")
    overflow_to_sample = inputs.pop("overflow_to_sample_mapping", None)
    
    # Move to device
    input_ids = inputs["input_ids"].to(device)
    attention_mask = inputs["attention_mask"].to(device)
    token_type_ids = inputs["token_type_ids"].to(device)
    
    with torch.no_grad():
        start_logits, end_logits = model(input_ids, attention_mask, token_type_ids)
    
    # Find best answer across all chunks
    best_score = -1e9
    best_answer = ""
    
    for i in range(len(start_logits)):
        start_scores = start_logits[i].cpu().numpy()
        end_scores = end_logits[i].cpu().numpy()
        offsets = offset_mapping[i].numpy()
        
        # Get top N_BEST_SIZE start and end positions
        start_indices = np.argsort(start_scores)[-N_BEST_SIZE:]
        end_indices = np.argsort(end_scores)[-N_BEST_SIZE:]
        
        for start_idx in start_indices:
            for end_idx in end_indices:
                # Skip invalid spans
                if start_idx > end_idx or end_idx - start_idx + 1 > MAX_ANSWER_LEN:
                    continue
                if tuple(offsets[start_idx]) == (0, 0):  # Skip special tokens
                    continue
                
                score = start_scores[start_idx] + end_scores[end_idx]
                if score > best_score:
                    best_score = score
                    best_answer = context[offsets[start_idx][0]:offsets[end_idx][1]]
    
    return best_answer if best_answer else "[No answer found]"


def normalize_text(text):
    text = text.lower()
    text = re.sub(f'[{re.escape(string.punctuation)}]', ' ', text)
    text = ' '.join(text.split())
    return text

def compute_em(prediction, reference):
    return float(normalize_text(prediction) == normalize_text(reference))

def compute_f1(prediction, reference):
    pred_tokens = normalize_text(prediction).split()
    ref_tokens = normalize_text(reference).split()

    if len(pred_tokens) == 0 or len(ref_tokens) == 0:
        return float(len(pred_tokens) == len(ref_tokens))

    common = Counter(pred_tokens) & Counter(ref_tokens)
    num_same = sum(common.values())

    if num_same == 0:
        return 0.0

    precision = num_same / len(pred_tokens)
    recall = num_same / len(ref_tokens)
    f1 = (2 * precision * recall) / (precision + recall)
    return f1

def compute_bleu(prediction, reference):
    pred_tokens = normalize_text(prediction).split()
    ref_tokens = [normalize_text(reference).split()]
    smoothing = SmoothingFunction().method1
    bleu = sentence_bleu(ref_tokens, pred_tokens, smoothing_function=smoothing)
    return bleu

def compute_rouge(prediction, reference):
    scorer = rouge_scorer.RougeScorer(
        ['rouge1', 'rouge2', 'rougeL'], use_stemmer=True
    )
    scores = scorer.score(reference, prediction)
    return {
        'rouge1': scores['rouge1'].fmeasure,
        'rouge2': scores['rouge2'].fmeasure,
        'rougeL': scores['rougeL'].fmeasure
    }

def compute_loss(context, question, reference_answer):
    """Compute loss for BERT extractive QA"""
    inputs = tokenizer(
        question,
        context,
        truncation="only_second",
        max_length=MAX_LEN,
        return_offsets_mapping=True,
        return_token_type_ids=True,
        padding="max_length",
        return_tensors="pt"
    )
    
    offset_mapping = inputs.pop("offset_mapping")
    
    # Find reference answer positions in context
    answer_start_char = context.find(reference_answer)
    if answer_start_char == -1:
        return 0.0  # Answer not found in context
    
    answer_end_char = answer_start_char + len(reference_answer)
    
    # Find token positions
    offsets = offset_mapping[0].numpy()
    start_position = 0
    end_position = 0
    
    for idx, (start, end) in enumerate(offsets):
        if start <= answer_start_char < end:
            start_position = idx
        if start < answer_end_char <= end:
            end_position = idx
            break
    
    # Move to device
    input_ids = inputs["input_ids"].to(device)
    attention_mask = inputs["attention_mask"].to(device)
    token_type_ids = inputs["token_type_ids"].to(device)
    
    with torch.no_grad():
        start_logits, end_logits = model(input_ids, attention_mask, token_type_ids)
        
        loss_fn = nn.CrossEntropyLoss()
        start_loss = loss_fn(start_logits, torch.tensor([start_position]).to(device))
        end_loss = loss_fn(end_logits, torch.tensor([end_position]).to(device))
        loss = (start_loss + end_loss) / 2
    
    return loss.item()


# -----------------------------
# Init Session State
# -----------------------------
if "context" not in st.session_state:
    st.session_state.context = ""
if "question" not in st.session_state:
    st.session_state.question = ""
if "reference" not in st.session_state:
    st.session_state.reference = ""
if "example_idx" not in st.session_state:
    st.session_state.example_idx = 0

# -----------------------------
# Sidebar
# -----------------------------
st.sidebar.header(" Settings")

st.sidebar.markdown("---")
st.sidebar.header(" Load SQuAD Example")

# Example index selector (controls which example load uses)
example_idx = st.sidebar.number_input(
    "Example Index",
    min_value=0,
    max_value=len(squad_dataset) - 1,
    value=st.session_state.example_idx,
    step=1
)
if st.sidebar.button(" Random Example", use_container_width=True):
    idx = random.randint(0, len(squad_dataset) - 1)
    ex = squad_dataset[idx]
    st.session_state.context = ex["context"]
    st.session_state.question = ex["question"]
    st.session_state.reference = ex["answers"]["text"][0]
    st.session_state.example_idx = idx
    st.rerun()

if st.sidebar.button(" Load Example", use_container_width=True):
    idx = int(example_idx)
    ex = squad_dataset[idx]
    st.session_state.context = ex["context"]
    st.session_state.question = ex["question"]
    st.session_state.reference = ex["answers"]["text"][0]
    st.session_state.example_idx = idx
    st.rerun()

if st.sidebar.button(" Clear Example", use_container_width=True):
    st.session_state.context = ""
    st.session_state.question = ""
    st.session_state.reference = ""
    st.rerun()


st.sidebar.markdown("---")
st.sidebar.info(
    f"**Device:** {' GPU' if device == 'cuda' else '💻 CPU'}\n\n"
    f"**SQuAD Examples:** {len(squad_dataset):,}"
)

# -----------------------------
# Main UI
# -----------------------------
col1, col2 = st.columns(2)

with col1:
    st.subheader(" Context")
    context = st.text_area(
        "Enter context passage:",
        key="context",  # value comes from st.session_state.context
        height=220,
        placeholder="Example: The Eiffel Tower is located in Paris and was built in 1889..."
    )

with col2:
    st.subheader(" Question")
    question = st.text_area(
        "Enter question:",
        key="question",  # value comes from st.session_state.question
        height=220,
        placeholder="Example: Where is the Eiffel Tower located?"
    )

st.markdown("---")

st.subheader(" Reference Answer (Optional)")
reference_answer = st.text_input(
    "Enter reference answer for evaluation (auto-filled from SQuAD):",
    key="reference",  # value comes from st.session_state.reference
    placeholder="Example: Paris"
)

st.markdown("---")

# -----------------------------
# Generate and Evaluate
# -----------------------------
if st.button("🚀 Generate Answer & Evaluate", use_container_width=True, type="primary"):
    if not context.strip():
        st.error("Please enter context.")
    elif not question.strip():
        st.error("Please enter a question.")
    else:
        with st.spinner("Generating answer..."):
            prediction = answer_question(context, question)

        st.success("✅ Generated Answer")
        st.markdown(f"### 💡 {prediction}")

        if reference_answer.strip():
            st.markdown("---")
            st.header("📊 Evaluation Metrics")

            with st.spinner("Computing metrics..."):
                em_score = compute_em(prediction, reference_answer)
                f1_score = compute_f1(prediction, reference_answer)
                bleu_score = compute_bleu(prediction, reference_answer)
                rouge_scores = compute_rouge(prediction, reference_answer)
                loss_value = compute_loss(context, question, reference_answer)

            col_pred, col_ref = st.columns(2)
            with col_pred:
                st.info(f"**Prediction:** {prediction}")
            with col_ref:
                st.success(f"**Reference:** {reference_answer}")

            st.markdown("---")
            st.markdown("### 📏 Metric Scores")

            metric_col1, metric_col2, metric_col3 = st.columns(3)
            with metric_col1:
                st.metric(
                    label="🎯 Exact Match (EM)",
                    value=f"{em_score:.4f}",
                    delta="Perfect" if em_score == 1.0 else None
                )
            with metric_col2:
                st.metric(
                    label="📊 F1 Score",
                    value=f"{f1_score:.4f}",
                    delta="Excellent" if f1_score > 0.8 else ("Good" if f1_score > 0.5 else None)
                )
            with metric_col3:
                st.metric(
                    label="🔤 BLEU Score",
                    value=f"{bleu_score:.4f}",
                    delta="High" if bleu_score > 0.5 else None
                )

            st.markdown("#### 🌹 ROUGE Scores")
            rouge_col1, rouge_col2, rouge_col3 = st.columns(3)
            with rouge_col1:
                st.metric("ROUGE-1", f"{rouge_scores['rouge1']:.4f}")
            with rouge_col2:
                st.metric("ROUGE-2", f"{rouge_scores['rouge2']:.4f}")
            with rouge_col3:
                st.metric("ROUGE-L", f"{rouge_scores['rougeL']:.4f}")

            st.markdown("---")
            loss_col1, loss_col2, loss_col3 = st.columns([1, 1, 1])
            with loss_col2:
                st.metric(
                    label="📉 Cross-Entropy Loss",
                    value=f"{loss_value:.4f}",
                    delta="Low" if loss_value < 1.0 else ("Medium" if loss_value < 3.0 else "High"),
                    delta_color="inverse"
                )

            with st.expander("ℹ️ Metric Explanations"):
                st.markdown("""
- **Exact Match (EM)**: 1.0 if prediction exactly matches reference (after normalization), 0.0 otherwise
- **F1 Score**: Harmonic mean of precision and recall at token level (0.0 to 1.0)
- **BLEU**: Measures n-gram overlap between prediction and reference (0.0 to 1.0)
- **ROUGE-1**: Unigram overlap between prediction and reference
- **ROUGE-2**: Bigram overlap between prediction and reference
- **ROUGE-L**: Longest common subsequence based metric
- **Loss**: Cross-entropy loss (lower is better)
""")
