# 🩺 Multilingual Medical Chatbot (चिकित्सा AI)

A bilingual (English and नेपाली) medical question-answering chatbot built with
Retrieval-Augmented Generation (RAG). Users can ask health questions in English or
Nepali. The bot finds relevant passages in a medical knowledge base and answers in
the same language the question was asked in.

## ✨ Features

- **Bilingual:** understands and replies in English or Nepali, matching the language of the question.
- **RAG pipeline:** answers are grounded in your own documents (PDFs and FAQ/doctor JSON files), not just in what the model already knows.
- **Conversation memory:** follow-up questions are rewritten into standalone questions using the chat history, so context carries across turns.
- **Self-hosted LLM:** uses an [Ollama](https://ollama.com) model, with optional basic-auth for a remote Ollama server.
- **Cleaned output:** strips `<think>…</think>` reasoning tags from reasoning models' replies.
- **Safety disclaimer:** every answer ends with a bilingual "not a substitute for professional medical advice" notice.
- **Streamlit chat UI:** chat interface with timestamps and a "Clear Chat History" button.

## 🏗️ Architecture

    data/ (PDFs, FAQ JSON, doctors JSON)
          │
          ▼
    multilingual_vectorstore.py ──► chunk (500 chars, 50 overlap)
          │                         embed (paraphrase-multilingual-mpnet-base-v2)
          ▼
    FAISS index (vectorstore/db_faiss_multilingual)
          │
          ▼
    app.py (Streamlit) ──► ConversationalRetrievalChain (top-5 retrieval)
          │                 + ChatOllama LLM
          ▼
    Answer in the user's language + medical disclaimer

## 🧰 Tech Stack

| Component    | Tool |
|--------------|------|
| UI           | Streamlit |
| Orchestration| LangChain (`ConversationalRetrievalChain`, `ConversationBufferMemory`) |
| LLM          | Ollama via `langchain_ollama.ChatOllama` |
| Embeddings   | `sentence-transformers/paraphrase-multilingual-mpnet-base-v2` (HuggingFace) |
| Vector store | FAISS (local). ChromaDB server support is experimental (`test.py`) |
| Deployment   | Docker |

## 📁 Project Structure

| File | Purpose |
|------|---------|
| `app.py` | Streamlit chatbot app |
| `multilingual_vectorstore.py` | Builds the FAISS index from files in `data/` |
| `test.py` | Experimental: incremental ingestion into a remote ChromaDB, with deduplication by SHA-256 IDs and support for a `doctors.json` schema |
| `data/` | Source documents: `*.pdf` and `*faq*.json` (`{"en": [{q, a}], "ne": [{q, a}]}`) |
| `Dockerfile` | Container image |
