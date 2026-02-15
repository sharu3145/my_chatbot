import faiss
import requests
from sentence_transformers import SentenceTransformer
from pypdf import PdfReader

# Load embedding model
embedder = SentenceTransformer("all-MiniLM-L6-v2")

# Read PDF
reader = PdfReader("data/CPR_Handbook.pdf")

text = ""
for page in reader.pages:
    text += page.extract_text() + "\n"

# Split into chunks
def chunk_text(text, chunk_size=500, overlap=100):
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]
        if len(chunk.strip()) > 100:
            chunks.append(chunk)
        start = end - overlap
    return chunks

chunks = chunk_text(text)


# Create embeddings
embeddings = embedder.encode(chunks)

# Create FAISS index
dimension = embeddings.shape[1]
index = faiss.IndexFlatL2(dimension)
index.add(embeddings)

print("📄 PDF RAG Chatbot ready (type 'exit' to quit)")

while True:
    query = input("You: ")
    if query.lower() == "exit":
        break

    q_embedding = embedder.encode([query])

    _, results = index.search(q_embedding, k=3)
    context = "\n".join([chunks[i] for i in results[0]])

    prompt = f"""
Answer the question using ONLY the context below.

Context:
{context}

Question:
{query}

Answer:
"""

    response = requests.post(
        "http://localhost:11434/api/generate",
        json={
            "model": "llama3",
            "prompt": prompt,
            "stream": False
        }
    )

    print("Bot:", response.json()["response"])
