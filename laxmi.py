# app.py
import streamlit as st
import fitz  # PyMuPDF
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from transformers import pipeline

# Initialize
st.set_page_config(page_title="StudyMate", page_icon="📘")
st.title("📘 StudyMate – AI PDF Q&A System (Free Version)")

uploaded_file = st.file_uploader("Upload your PDF", type="pdf")

if uploaded_file:
    # Extract text from PDF
    doc = fitz.open(stream=uploaded_file.read(), filetype="pdf")
    text = ""
    for page in doc:
        text += page.get_text()

    # Split into chunks
    chunks = [text[i:i+500] for i in range(0, len(text), 500)]

    # Embeddings
    model = SentenceTransformer("all-MiniLM-L6-v2")
    embeddings = model.encode(chunks)
    dimension = embeddings.shape[1]

    # Store in FAISS
    index = faiss.IndexFlatL2(dimension)
    index.add(np.array(embeddings))

    # Hugging Face Q&A model
    qa_pipeline = pipeline("text2text-generation", model="google/flan-t5-base")

    # Chat Interface
    question = st.text_input("Ask a question from your PDF:")

    if question:
        q_embed = model.encode([question])
        _, idx = index.search(np.array(q_embed), k=3)  # top 3 matches
        context = " ".join([chunks[i] for i in idx[0]])

        # Use Hugging Face model instead of OpenAI
        prompt = f"Answer the question based on the context.\nContext: {context}\nQuestion: {question}\nAnswer:"
        response = qa_pipeline(prompt, max_new_tokens=200)

        st.write("### 📖 Answer:")
        st.write(response[0]['generated_text'])
