# Lecture Assistant — AI-Powered PDF Summariser, Quiz Generator & Chatbot

> Upload your lecture notes and instantly get summaries, quizzes, flashcards, and a chatbot that answers questions directly from your material.

---

## What it does

Students spend hours reading dense lecture PDFs. Lecture Assistant transforms static notes into an interactive study companion using **Google Gemini 2.0 Flash** and **ChromaDB vector search** — all in a single Streamlit interface.

---

## Key Features

- **PDF Summarisation** — extracts and summarises lecture content into clear, concise notes
- **Quiz Generation** — generates 5 MCQs (4 options each) with correct answer explanations and live scoring (+1 per correct answer)
- **Flashcard Creation** — auto-extracts 3 key term-definition pairs for quick revision
- **AI Chatbot (Q&A)** — answers any question about the uploaded PDF using RAG (retrieval-augmented generation)
- **Semantic Vector Search** — PDF is chunked, embedded via `models/embedding-001`, and stored in ChromaDB for accurate context retrieval

---

## Tech Stack

| Component | Technology |
|---|---|
| UI | Streamlit |
| LLM | Google Gemini 2.0 Flash (`gemini-2.0-flash`) |
| Embeddings | Gemini `models/embedding-001` |
| Vector Database | ChromaDB (in-memory client) |
| PDF Extraction | pdfplumber |
| Language | Python |

---

## How it works

```
User uploads PDF
      ↓
pdfplumber extracts full text
      ↓
Text split into 500-word chunks
      ↓
Chunks embedded via Gemini embedding-001 → stored in ChromaDB
      ↓
Gemini 2.0 Flash generates summary, 5 MCQs + 3 flashcards
      ↓
Chatbot: user query → ChromaDB retrieves top 3 relevant chunks
      → Gemini answers from retrieved context (RAG)
```

---

## Project Structure

```
Lecture-Assistant/
└── app.py      # Single-file Streamlit app containing:
                #   - PDF extraction (pdfplumber)
                #   - Text chunking
                #   - ChromaDB setup + GeminiEmbeddingFunction class
                #   - generate_summary()
                #   - generate_quiz_flashcards() → returns JSON
                #   - chatbot() → RAG-based Q&A
                #   - Streamlit UI with session state management
```

---

## Running Locally

```bash
git clone https://github.com/kirti734/Lecture-Assistant
cd Lecture-Assistant
pip install streamlit pdfplumber chromadb google-generativeai
```

Add your Gemini API key inside `app.py`:
```python
GOOGLE_API_KEY = "your_gemini_api_key_here"
```

Then run:
```bash
streamlit run app.py
```

---

## Implementation Highlights

- **Custom `GeminiEmbeddingFunction`** — subclasses ChromaDB's `EmbeddingFunction` to use Gemini's `embed_content()` with `retrieval_document` task type
- **Structured JSON output** — quiz and flashcards returned as parsed JSON from Gemini with robust fallback parsing
- **Streamlit session state** — quiz answers, summary, and chat history preserved across interactions without page reloads
- **Stateless chatbot reset** — conversation can be cleared independently of the uploaded document

---
