import torch
import streamlit as st
from transformers import T5Tokenizer, T5ForConditionalGeneration

# Page configuration
st.set_page_config(
    page_title="T5 QA System",
    page_icon="🤖",
    layout="wide"
)

st.title("📚 T5 Question Answering System")
st.markdown("---")

# Load model and tokenizer (cached to avoid reloading)
@st.cache_resource
def load_model():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = T5Tokenizer.from_pretrained("t5_qa_model")
    model = T5ForConditionalGeneration.from_pretrained("t5_qa_model").to(device)
    model.eval()
    return tokenizer, model, device

tokenizer, model, device = load_model()

# Function to answer question
def answer_question(context, question, use_beam_search=False):
    prompt = f"question: {question} context: {context}"
    
    input_ids = tokenizer(
        prompt,
        return_tensors="pt",
        max_length=512,
        truncation=True
    ).input_ids.to(device)
    
    with torch.no_grad():
        output_ids = model.generate(
            input_ids,
            max_length=64,
            num_beams=4 if use_beam_search else 1,
            early_stopping=True
        )
    
    return tokenizer.decode(output_ids[0], skip_special_tokens=True)

# Sidebar for configuration
st.sidebar.header("⚙️ Configuration")
use_beam_search = st.sidebar.checkbox("Use Beam Search (slower but better quality)", value=False)
st.sidebar.markdown("---")
st.sidebar.info(
    "**Device Info:**\n\n"
    f"Using: {'🔥 GPU (CUDA)' if device == 'cuda' else '💻 CPU'}"
)

# Main interface
col1, col2 = st.columns(2)

with col1:
    st.subheader("📝 Context")
    context = st.text_area(
        "Enter the context/passage:",
        height=200,
        placeholder="Example: The Eiffel Tower is located in Paris and was built in 1889.",
        key="context"
    )

with col2:
    st.subheader("❓ Question")
    question = st.text_area(
        "Enter your question:",
        height=200,
        placeholder="Example: Where is the Eiffel Tower located?",
        key="question"
    )

st.markdown("---")

# Generate answer
if st.button("🔍 Generate Answer", use_container_width=True):
    if not context.strip():
        st.error("⚠️ Please enter a context/passage")
    elif not question.strip():
        st.error("⚠️ Please enter a question")
    else:
        with st.spinner("⏳ Generating answer..."):
            answer = answer_question(context, question, use_beam_search)
            
        st.success("✅ Answer Generated!")
        st.markdown("### 💡 Answer")
        st.markdown(f"**{answer}**")

# Example section
st.markdown("---")
st.subheader("📌 Example")

if st.button("Load Example"):
    example_context = "The Eiffel Tower is located in Paris and was built in 1889. It was designed by Gustave Eiffel and stands 330 meters tall."
    example_question = "Where is the Eiffel Tower located?"
    
    st.session_state.context = example_context
    st.session_state.question = example_question
    st.rerun()

col1, col2 = st.columns(2)
with col1:
    st.code("Context: The Eiffel Tower is located in Paris and was built in 1889.", language="text")
with col2:
    st.code("Question: Where is the Eiffel Tower located?", language="text")
