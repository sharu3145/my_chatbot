import streamlit as st
from scipy.spatial import cKDTree
import numpy as np

import requests
from sentence_transformers import SentenceTransformer
from pypdf import PdfReader

# ================= CONFIG =================
PDF_PATH = "data/CPR_Handbook.pdf"
OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL_NAME = "phi3:mini"   # faster model

# ================= UI =================
st.set_page_config(page_title="📄 CPR Handbook Chatbot", layout="wide")
st.title("📄 CPR Handbook Chatbot")
st.write("Ask questions based only on the CPR PDF")

# ================= EMBEDDINGS =================
@st.cache_resource
def load_embedder():
    return SentenceTransformer("all-MiniLM-L6-v2")

embedder = load_embedder()

# ================= PDF =================
@st.cache_resource
def load_pdf_text():
    reader = PdfReader(PDF_PATH)
    text = ""
    for page in reader.pages:
        if page.extract_text():
            text += page.extract_text() + "\n"
    return text

pdf_text = load_pdf_text()

# ================= CHUNKING =================
def chunk_text(text, chunk_size=400, overlap=80):
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]
        if len(chunk.strip()) > 100:
            chunks.append(chunk)
        start = end - overlap
    return chunks

chunks = chunk_text(pdf_text)

# ================= VECTOR STORE =================
@st.cache_resource
def build_index(chunks):
    embeddings = embedder.encode(chunks)
    tree = cKDTree(embeddings)  # Use SciPy KD-tree instead of FAISS
    return embeddings, tree

embeddings, tree = build_index(chunks)


# ================= CHAT MEMORY =================
if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    st.chat_message(msg["role"]).write(msg["content"])

# ================= CHAT =================
query = st.chat_input("Ask a CPR question...")

if query:
    st.chat_message("user").write(query)
    st.session_state.messages.append({"role": "user", "content": query})

    # ---- RETRIEVE CONTEXT ----
    q_embedding = embedder.encode([query])
    distances, indices = tree.query(q_embedding, k=2)
    context = "\n".join([chunks[i] for i in indices[0]])


    # ---- PROMPT (THIS WAS THE MISSING PART) ----
    prompt = f"""
You are a CPR assistant.
Answer ONLY using the context below.
If the answer is not in the context, say "I don't know."

Context:
{context}

Question:
{query}

Answer:
"""

    # ---- OLLAMA CALL ----
    with st.spinner("Thinking..."):
        try:
            response = requests.post(
                OLLAMA_URL,
                json={
                    
                    "model": MODEL_NAME,
                    "prompt": prompt,
                    "stream": False
                },
                timeout=180
            )
            response.raise_for_status()
            answer = response.json().get("response", "No response from model")

        except Exception as e:
            answer = f"⚠️ Ollama error: {e}"

    st.chat_message("assistant").write(answer)
    st.session_state.messages.append({"role": "assistant", "content": answer})
