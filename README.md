# Conversational RAG Chatbot

A multi-document Q&A application built with Python, LangChain, Google Gemini, ChromaDB, and Streamlit. It lets users upload one or multiple PDF, TXT, and CSV files, ask follow-up questions naturally, and inspect both the rewritten standalone query and inline source citations for every answer.

## Key Features

- **Multi-Document Ingestion:** Upload single or multiple PDF, TXT, and CSV files, split them into chunks, and index embeddings locally in ChromaDB.
- **Standalone Query Rewriting:** Resolves follow-up pronouns and references into standalone search queries before retrieval, while skipping the rewrite call on Turn 1 to avoid an unnecessary LLM round trip.
- **Bounded Conversation Memory:** Enforces a configurable token budget (default `800` tokens) by summarizing older turns while keeping the most recent turn verbatim.
- **Grounded Answers with Citations:** Answers strictly from retrieved context, attaches inline `[chunk_id]` source citations, and refuses to guess when the documents lack the required information.
- **Gemini Response Parsing:** Uses an `extract_text` helper in `src/llm.py` to normalize structured content-block responses (including signature metadata) returned by Gemini models into clean text before storing them in memory or displaying them.
- **Offline Testing & Evaluation:** Includes 27 offline `pytest` unit and pipeline tests (covering memory limits, query rewriting, and exact LLM call order) plus `eval/side_by_side_demo.py`.

## Tech Stack

- **Language:** Python 3.11+
- **LLM & Embeddings:** Google Gemini API (`gemini-2.5-flash`, `models/gemini-embedding-001`) via `langchain-google-genai`
- **Orchestration & Vector DB:** LangChain, ChromaDB
- **Frontend:** Streamlit
- **Testing & Config:** Pytest, `python-dotenv`

## Project Structure

```text
Conversational-RAG-Chatbot/
├── .streamlit/
│   └── config.toml             # Light theme configuration
├── assets/
│   └── favicon.png             # Optional browser tab icon
├── data/
│   └── sample/                 # Sample documents for testing
├── eval/
│   └── side_by_side_demo.py    # Query rewriting comparison script
├── src/
│   ├── chunking.py             # Document chunking logic
│   ├── llm.py                  # Gemini chat/embedding setup & extract_text helper
│   ├── loaders.py              # PDF, TXT, and CSV loaders
│   ├── memory.py               # Bounded token-budget conversation history
│   ├── query_rewrite.py        # Standalone query rewriting & turn summarization
│   ├── rag.py                  # End-to-end ConversationalRAGPipeline
│   └── vectorstore.py          # ChromaDB indexing and retrieval
├── tests/                      # 27 offline pytest unit and pipeline tests
├── .env.example                # Environment variable template
├── .gitignore
├── app.py                      # Streamlit UI
└── requirements.txt
```

## Local Setup

### Prerequisites

- Python 3.11+
- Google Gemini API key from [Google AI Studio](https://aistudio.google.com/apikey)

### 1. Clone the Repository

```bash
git clone https://github.com/ialokvishwakarma/conversational-rag-chatbot.git
cd conversational-rag-chatbot
```

### 2. Create a Virtual Environment & Install Dependencies

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Configure Environment Variables

Copy `.env.example` to `.env` and add your Gemini API key:

```env
GOOGLE_API_KEY=your_gemini_api_key_here
RAG_CHAT_MODEL=gemini-2.5-flash
RAG_EMBEDDING_MODEL=models/gemini-embedding-001
```

*Note:* If you previously indexed documents using a different embedding model (such as OpenAI), delete the local `chroma_db/` folder before re-indexing so embedding dimensions match.

### 4. Run the App

```bash
streamlit run app.py
```

Open the local URL printed by Streamlit (typically `http://localhost:8501`).

### 5. Run the Offline Tests

```bash
pytest
```
