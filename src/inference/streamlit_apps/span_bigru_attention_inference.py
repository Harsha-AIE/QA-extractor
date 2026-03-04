import json
import re
import torch
import streamlit as st
from pathlib import Path

# ============================================================
# CONFIG (must match training)
# ============================================================
class Config:
    embedding_dim = 256
    encoder_hidden = 256
    decoder_hidden = 512
    encoder_layers = 1
    decoder_layers = 1
    dropout = 0.25

    max_input_len = 320
    max_target_len = 40

    PAD_TOKEN = "<PAD>"
    UNK_TOKEN = "<UNK>"
    SOS_TOKEN = "<SOS>"
    EOS_TOKEN = "<EOS>"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ============================================================
# TOKENIZER
# ============================================================
def simple_tokenize(text: str):
    return re.findall(r"[A-Za-z]+|\d+|[^\w\s]", text.lower())


# ============================================================
# VOCAB
# ============================================================
class Vocabulary:
    def __init__(self, word2idx, idx2word, config: Config):
        self.word2idx = word2idx
        self.idx2word = {int(k): v for k, v in idx2word.items()}
        self.config = config

    def encode(self, text, max_len=None):
        toks = simple_tokenize(text)
        if max_len:
            toks = toks[:max_len]
        return [
            self.word2idx.get(t, self.word2idx[self.config.UNK_TOKEN])
            for t in toks
        ]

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


# ============================================================
# MODEL (same as training)
# ============================================================
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


class BahdanauAttention(nn.Module):
    def __init__(self, encoder_out_dim, decoder_hidden):
        super().__init__()
        self.W_h = nn.Linear(encoder_out_dim, decoder_hidden, bias=False)
        self.W_s = nn.Linear(decoder_hidden, decoder_hidden, bias=False)
        self.v = nn.Linear(decoder_hidden, 1, bias=False)

    def forward(self, decoder_hidden, encoder_outputs, mask=None):
        B, T, _ = encoder_outputs.size()
        dec = decoder_hidden.unsqueeze(1).expand(-1, T, -1)
        scores = self.v(torch.tanh(self.W_h(encoder_outputs) + self.W_s(dec))).squeeze(-1)

        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e4)

        attn = F.softmax(scores, dim=1)
        context = torch.bmm(attn.unsqueeze(1), encoder_outputs).squeeze(1)
        return context, attn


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
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, input_ids, input_lens):
        emb = self.dropout(self.embedding(input_ids))
        packed = pack_padded_sequence(
            emb, input_lens.cpu(), batch_first=True, enforce_sorted=False
        )
        outputs, hidden = self.gru(packed)
        outputs, _ = pad_packed_sequence(outputs, batch_first=True)
        return outputs, hidden


class DecoderGRU(nn.Module):
    def __init__(self, vocab_size, embedding_dim, decoder_hidden, encoder_hidden, num_layers, dropout):
        super().__init__()
        self.enc_out_dim = encoder_hidden * 2
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.attention = BahdanauAttention(self.enc_out_dim, decoder_hidden)
        self.gru = nn.GRU(
            embedding_dim + self.enc_out_dim,
            decoder_hidden,
            num_layers=num_layers,
            batch_first=True,
        )
        self.out = nn.Linear(decoder_hidden, vocab_size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, input_token, hidden, encoder_outputs, encoder_mask):
        emb = self.dropout(self.embedding(input_token))
        context, _ = self.attention(hidden[-1], encoder_outputs, encoder_mask)
        gru_in = torch.cat([emb, context.unsqueeze(1)], dim=2)
        output, hidden = self.gru(gru_in, hidden)
        logits = self.out(output.squeeze(1))
        return logits, hidden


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

        bridge_in = config.encoder_hidden * 2 * config.encoder_layers
        bridge_out = config.decoder_hidden * config.decoder_layers
        self.bridge = nn.Linear(bridge_in, bridge_out)

    def encode(self, input_ids, input_lens):
        enc_out, enc_hidden = self.encoder(input_ids, input_lens)
        max_len = enc_out.size(1)

        mask = (
            torch.arange(max_len, device=input_ids.device)[None, :]
            < input_lens[:, None]
        )

        B = input_ids.size(0)
        enc_hidden = enc_hidden.permute(1, 0, 2).contiguous().view(B, -1)
        dec_hidden = self.bridge(enc_hidden)
        dec_hidden = dec_hidden.view(
            B, self.config.decoder_layers, self.config.decoder_hidden
        ).permute(1, 0, 2)

        return enc_out, dec_hidden, mask

    @torch.no_grad()
    def greedy_decode(self, input_ids, input_lens, vocab: Vocabulary):
        self.eval()
        enc_out, dec_hidden, mask = self.encode(input_ids, input_lens)

        sos = vocab.word2idx[self.config.SOS_TOKEN]
        eos = vocab.word2idx[self.config.EOS_TOKEN]

        dec_in = torch.tensor([[sos]], device=input_ids.device)
        decoded = []

        for _ in range(self.config.max_target_len - 1):
            logits, dec_hidden = self.decoder(dec_in, dec_hidden, enc_out, mask)
            nxt = logits.argmax(dim=1).item()
            if nxt == eos:
                break
            decoded.append(nxt)
            dec_in = torch.tensor([[nxt]], device=input_ids.device)

        return vocab.decode(decoded)


# ============================================================
# STREAMLIT APP
# ============================================================
st.set_page_config(page_title="GRU Seq2Seq QA", layout="centered")
st.title("🧠 GRU Seq2Seq Question Answering")
MODEL_PATH = "output/gru_seq2seq_1hr_20260126_112644.pt"
VOCAB_PATH = "output/vocab_gru_seq2seq_1hr_20260126_112644.json"

@st.cache_resource
def load_model(model_path, vocab_path):
    cfg = Config()

    with open(vocab_path, "r") as f:
        vocab_data = json.load(f)

    vocab = Vocabulary(
        vocab_data["word2idx"],
        vocab_data["idx2word"],
        cfg
    )

    model = Seq2SeqQA_GRU(cfg, vocab_size=len(vocab.word2idx))
    ckpt = torch.load(model_path, map_location=cfg.device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(cfg.device)
    model.eval()

    return model, vocab, cfg


if MODEL_PATH and VOCAB_PATH:
    model, vocab, cfg = load_model(MODEL_PATH, VOCAB_PATH)

    context = st.text_area("Context", height=220)
    question = st.text_input("Question")

    if st.button("Answer"):
        if not context or not question:
            st.warning("Please provide both context and question.")
        else:
            text = f"question: {question} context: {context}"
            ids = vocab.encode(text, cfg.max_input_len)

            input_ids = torch.tensor([ids]).to(cfg.device)
            input_lens = torch.tensor([len(ids)]).to(cfg.device)

            answer = model.greedy_decode(input_ids, input_lens, vocab)

            st.subheader("✅ Answer")
            st.write(answer)
else:
    st.info("Please provide the model checkpoint and vocab file paths to load the model.")
    st.subheader("❓ Question")