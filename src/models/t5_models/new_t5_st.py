import torch
import streamlit as st
from transformers import T5Tokenizer, T5ForConditionalGeneration
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from rouge_score import rouge_scorer
from collections import Counter
import string
import re
from datasets import load_dataset
import random

# -----------------------------
# Page Config
# -----------------------------
st.set_page_config(
    page_title="T5 SQuAD QA System",
    page_icon="O",
    layout="wide"
)

st.title(" Question Answering System (T5)")
st.markdown("Fine-tuned on **SQuAD**")

# -----------------------------
# Load Model (Cached)
# -----------------------------
@st.cache_resource
def load_model():
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # tokenizer directory you saved earlier
    tokenizer = T5Tokenizer.from_pretrained("t5_squad_final")

    model = T5ForConditionalGeneration.from_pretrained("t5-small")
    state_dict = torch.load("t5_squad_final.pt", map_location=device)
    model.load_state_dict(state_dict, strict=False)
    model.to(device)
    model.eval()

    return tokenizer, model, device

tokenizer, model, device = load_model()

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
def answer_question(context, question, beam_search=True):
    prompt = f"question: {question} context: {context}"

    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        max_length=384,
        truncation=True
    ).to(device)

    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_length=64,
            num_beams=4 if beam_search else 1,
            early_stopping=True
        )

    return tokenizer.decode(output_ids[0], skip_special_tokens=True)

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
    prompt = f"question: {question} context: {context}"

    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        max_length=384,
        truncation=True
    ).to(device)

    labels = tokenizer(
        reference_answer,
        return_tensors="pt",
        max_length=64,
        truncation=True
    ).input_ids.to(device)

    with torch.no_grad():
        outputs = model(**inputs, labels=labels)
        loss = outputs.loss.item()

    return loss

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
use_beam = st.sidebar.checkbox("Use Beam Search (better quality)", value=True)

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
    f"**Device:** {' GPU' if device == 'cuda' else 'CPU'}\n\n"
    f"**SQuAD Examples:** {len(squad_dataset):,}"
)

# -----------------------------
# Main UI
# -----------------------------
col1, col2 = st.columns(2)

with col1:
    st.subheader("Context")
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
if st.button(" Generate Answer & Evaluate", use_container_width=True, type="primary"):
    if not context.strip():
        st.error("Please enter context.")
    elif not question.strip():
        st.error("Please enter a question.")
    else:
        with st.spinner("Generating answer..."):
            prediction = answer_question(context, question, use_beam)

        st.success(" Generated Answer")
        st.markdown(f"### 💡 {prediction}")

        if reference_answer.strip():
            st.markdown("---")
            st.header(" Evaluation Metrics")

            with st.spinner("Computing metrics..."):
                em_score = compute_em(prediction, reference_answer)
                f1_score = compute_f1(prediction, reference_answer)
                bleu_score = compute_bleu(prediction, reference_answer)
                rouge_scores = compute_rouge(prediction, reference_answer)
                loss_value = compute_loss(context, question, reference_answer)

            col_pred, col_ref = st.columns(2)
            with col_pred:
                st.info(f"**Generated answer:** {prediction}")
            with col_ref:
                st.success(f"**Reference answer:** {reference_answer}")

            st.markdown("---")
            st.markdown("###  Metric Scores")

            metric_col1, metric_col2, metric_col3 = st.columns(3)
            with metric_col1:
                st.metric(
                    label=" Exact Match (EM)",
                    value=f"{em_score:.4f}",
                    delta="Perfect" if em_score == 1.0 else None
                )
            with metric_col2:
                st.metric(
                    label=" F1 Score",
                    value=f"{f1_score:.4f}",
                    delta="Excellent" if f1_score > 0.8 else ("Good" if f1_score > 0.5 else None)
                )
            with metric_col3:
                st.metric(
                    label=" BLEU Score",
                    value=f"{bleu_score:.4f}",
                    delta="High" if bleu_score > 0.5 else None
                )

            st.markdown("####  ROUGE Scores")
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
                    label=" Cross-Entropy Loss",
                    value=f"{loss_value:.4f}",
                    delta="Low" if loss_value < 1.0 else ("Medium" if loss_value < 3.0 else "High"),
                    delta_color="inverse"
                )

            with st.expander("ℹ Metric Explanations"):
                st.markdown("""
- **Exact Match (EM)**: 1.0 if prediction exactly matches reference (after normalization), 0.0 otherwise
- **F1 Score**: Harmonic mean of precision and recall at token level (0.0 to 1.0)
- **BLEU**: Measures n-gram overlap between prediction and reference (0.0 to 1.0)
- **ROUGE-1**: Unigram overlap between prediction and reference
- **ROUGE-2**: Bigram overlap between prediction and reference
- **ROUGE-L**: Longest common subsequence based metric
- **Loss**: Cross-entropy loss (lower is better)
""")
