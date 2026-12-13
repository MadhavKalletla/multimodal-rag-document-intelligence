# Multimodal RAG Document Intelligence

An AI-powered document question-answering system that extracts information from multiple document formats and generates context-aware answers using Retrieval-Augmented Generation (RAG).

## 1. Project Overview

This project allows users to upload documents and ask questions about their content.

It combines:
- Multi-format document text extraction and OCR.
- Token-aware text chunking.
- Semantic search using embeddings.
- Keyword-based search using BM25.
- Hybrid retrieval using Reciprocal Rank Fusion (RRF).
- LLM-based answer generation using Claude API, with Groq as a fallback.

## 2. System Architecture

```text
             Document Upload
                    |
                    v
             Document Router
                    |
                    v
              Text Extraction
          /         |          \
       PDF        Images       DOCX/TXT
        |            |
     PyMuPDF      Tesseract OCR
          \         /
           Extracted Text
                 |
                 v
           Text Chunking
              (tiktoken)
                 |
                 v
          BGE Embeddings
                 |
          +------+------+
          |             |
          v             v
       ChromaDB        BM25
    Vector Search   Keyword Search
          |             |
          +------+------+
                 |
                 v
          RRF Hybrid Fusion
                 |
                 v
          Relevant Chunks
                 |
                 v
          Claude API / Groq
                 |
                 v
          Contextual Answer
                 |
                 v
             Streamlit UI
```

## 3. Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core application logic |
| Streamlit | User interface |
| PyMuPDF | PDF text extraction |
| Tesseract OCR | Text extraction from scanned documents and images |
| Pytesseract | Python interface for Tesseract |
| Pillow | Image preprocessing |
| pdf2image | Converting PDF pages into images |
| Poppler | PDF rendering support |
| python-docx | DOCX text extraction |
| tiktoken | Token-aware text chunking |
| BGE (bge-large-en-v1.5) | Generating text embeddings |
| ChromaDB | Vector database and semantic retrieval |
| Rank-BM25 | Keyword-based retrieval |
| RRF | Combining retrieval rankings |
| Claude API | Primary LLM for answer generation |
| Groq API | Alternative LLM inference |

## 4. How the System Works

### Step 1: Document Upload and Text Extraction

Users can upload PDFs, scanned PDFs, DOCX, TXT files and images.

Different extraction methods are used depending on the file format:

- PyMuPDF extracts text from regular PDFs.
- Tesseract OCR extracts text from scanned PDFs and images.
- python-docx extracts text from Word documents.
- TXT files are processed through text decoding.

For scanned PDFs, pages are converted into images and preprocessed before OCR.

### Step 2: Text Chunking

The extracted text is divided into smaller chunks using token-aware chunking with tiktoken.

Chunking helps retrieve relevant portions of large documents instead of processing the entire document for every question.

### Step 3: Embedding Generation

The BGE embedding model converts each text chunk into a numerical vector representation.

These embeddings capture semantic information and help identify chunks with similar meanings.

### Step 4: Document Storage and Indexing

The system uses two retrieval approaches:

- **ChromaDB:** Stores vector embeddings for semantic similarity search.
- **BM25:** Indexes document text for keyword-based retrieval.

### Step 5: Hybrid Retrieval

When a user asks a question:

1. The question is processed for retrieval.
2. ChromaDB finds semantically similar chunks.
3. BM25 finds keyword-relevant chunks.
4. Reciprocal Rank Fusion combines both ranked result lists.
5. The most relevant chunks are selected as context.

### Step 6: Answer Generation

The retrieved chunks and user's question are sent to the Claude API.

The LLM generates an answer using the retrieved document context. If the primary Claude API is unavailable, the system can use the Groq API as a fallback.

### Step 7: User Interface

Streamlit provides the interface for:

- Uploading documents.
- Managing the document database.
- Asking questions.
- Viewing generated answers.
- Monitoring response times and chunk fusion scores.

## 5. Hybrid Retrieval Using RRF

The project combines semantic search and keyword search to improve document retrieval.

**Semantic Search:** Finds information based on meaning, even when the exact keywords are different.

**Keyword Search:** Finds information based on matching words using BM25.

**Reciprocal Rank Fusion (RRF):** Combines the rankings from both retrieval methods.

RRF formula:

\[
RRF(d)=\sum_{r \in R}\frac{1}{k+rank_r(d)}
\]

Where:

- \(d\) = retrieved document chunk.
- \(R\) = different ranked retrieval lists.
- \(rank_r(d)\) = position of the chunk in a retrieval list.
- \(k\) = constant, set to 60.

The chunks with higher combined RRF scores are prioritized.

## 6. Document Intelligence Capabilities

- **Multi-format support:** Processes PDFs, scanned PDFs, DOCX, TXT files and images.
- **OCR processing:** Extracts text from scanned documents and images using Tesseract.
- **Intelligent chunking:** Splits extracted content into manageable, token-aware chunks.
- **Semantic retrieval:** Uses BGE embeddings and ChromaDB to find contextually relevant information.
- **Keyword retrieval:** Uses BM25 to identify relevant content based on keyword matching.
- **Hybrid search:** Combines semantic and keyword retrieval using RRF.
- **Context-grounded answers:** Uses retrieved document content to generate answers.
- **Fallback support:** Uses Groq as an alternative when the primary Claude API is unavailable.

## 7. Installation and Execution

### Prerequisites

- Python
- Tesseract OCR
- Poppler

### Clone the Repository

```bash
git clone https://github.com/MadhavKalletla/multimodal-rag-document-intelligence.git

cd multimodal-rag-document-intelligence
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Configure API Keys

Create a `.env` file and configure the required API keys:

```env
ANTHROPIC_API_KEY=your_anthropic_api_key
GROQ_API_KEY=your_groq_api_key
```

### Run the Application

```bash
streamlit run src/app.py
```

Open the local URL displayed in the terminal to access the application.

## 8. Project Summary

**Project:** Multimodal RAG Document Intelligence

**Core Concept:** Retrieval-Augmented Generation with Hybrid Search

**Document Processing:** PyMuPDF, Tesseract OCR

**Embedding Model:** BGE-large-en-v1.5

**Vector Database:** ChromaDB

**Retrieval:** BM25 and Reciprocal Rank Fusion

**Primary LLM:** Claude API

**Fallback:** Groq API

**Frontend:** Streamlit
