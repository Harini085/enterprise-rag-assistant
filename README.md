
# Enterprise RAG-Based AI Knowledge Assistant

An AI-powered document question-answering system built using
Retrieval-Augmented Generation (RAG), LangChain, Groq API,
Sentence Transformers, FAISS, and Streamlit.

The application enables users to upload PDF documents, ask
natural-language questions, and receive context-grounded answers
with document and page-level citations.

## Features

- Multiple PDF document uploads
- PDF text extraction using PyMuPDF
- Recursive text chunking with overlapping context
- Local semantic embeddings using Sentence Transformers
- FAISS-based vector similarity search
- Adjustable retrieval distance threshold
- Fast LLM inference using Groq API
- Evidence-based answer generation
- Document and page-level source citations
- Insufficient-evidence handling
- Basic prompt injection mitigation
- Interactive Streamlit chat interface
- Cached embedding model
- Retrieval evaluation using Hit Rate and MRR

## Tech Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| Frontend | Streamlit |
| RAG Framework | LangChain |
| LLM Provider | Groq API |
| LLM Model | GPT-OSS-20B |
| Embedding Model | all-MiniLM-L6-v2 |
| Vector Database | FAISS |
| PDF Processing | PyMuPDF |
| Deep Learning | PyTorch |
| Testing | Pytest |
| Environment Configuration | python-dotenv |

## Architecture

```mermaid
flowchart TD
    A[PDF Documents] --> B[PyMuPDF Text Extraction]
    B --> C[LangChain Text Chunking]
    C --> D[Sentence Transformer Embeddings]
    D --> E[FAISS Vector Index]
    F[User Question] --> G[Query Embedding]
    G --> H[Semantic Similarity Search]
    E --> H
    H --> I[Relevance Threshold Filtering]
    I --> J{Evidence Available?}
    J -->|Yes| K[Groq GPT-OSS-20B]
    J -->|No| L[Insufficient Evidence]
    K --> M[Grounded Answer and Citations]
    M --> N[Streamlit Interface]
    L --> N
```

## How It Works

1. Users upload one or more PDF documents.
2. PyMuPDF extracts text and preserves page metadata.
3. LangChain splits text into 800-character chunks with
   120-character overlap.
4. Sentence Transformers generates normalized embeddings.
5. FAISS stores embeddings in an in-memory vector index.
6. User questions are converted into query embeddings.
7. The system retrieves the top four matching chunks.
8. Retrieved chunks are filtered using a distance threshold.
9. Relevant excerpts are sent to Groq for answer generation.
10. The generated answer and supporting evidence are displayed
    in Streamlit.

## Installation and Setup

### 1. Prerequisites

- Python 3.11 recommended
- Git
- Groq API key
- Internet connection

### 2. Clone the Repository

```bash
git clone https://github.com/Harini085/enterprise-rag-assistant.git
cd enterprise-rag-assistant
```

### 3. Create a Virtual Environment

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

macOS/Linux:

```bash
source .venv/bin/activate
```

### 4. Install Dependencies

```bash
python -m pip install -r requirements.txt
```

Verify dependency compatibility:

```bash
python -m pip check
```

### 5. Configure Groq API Key

Create an API key at:

https://console.groq.com/keys

Create a `.env` file in the project root:

```env
GROQ_API_KEY=your_groq_api_key
```

Never commit your actual API key to GitHub.

### 6. Run the Application

```bash
python -m streamlit run app.py
```

Open the application at:

http://localhost:8501

## Usage

1. Upload one or more text-based PDF documents.
2. Select the Groq model.
3. Configure the maximum retrieval distance.
4. Click **Build document index**.
5. Enter a question about the uploaded documents.
6. Inspect the generated answer and retrieved evidence.

Default configuration:

| Parameter | Value |
|---|---|
| LLM | openai/gpt-oss-20b |
| Chunk Size | 800 characters |
| Chunk Overlap | 120 characters |
| Top-K Retrieval | 4 |
| Distance Threshold | 1.5 |
| Temperature | 0 |
| API Timeout | 30 seconds |
| Maximum Retries | 2 |
| Embedding Device | CPU |

The retrieval threshold is adjustable and should be evaluated
for different document collections.

## Sample Questions

Upload `sample_docs/sample_policy.pdf` and try:

| Question | Expected Answer |
|---|---|
| How many annual leave days are allowed? | 20 days |
| What is the minimum password length? | 14 characters |
| What is the CEO's salary? | Insufficient evidence |

The sample documents contain fictional policies for
demonstration purposes.

## Evaluation

Run automated tests:

```bash
python -m pytest -v
```

Run retrieval evaluation:

```bash
python evaluate.py sample_docs sample_questions.json
```

Evaluation metrics:

- **Hit Rate:** Measures whether relevant evidence appears
  among the retrieved results.
- **Mean Reciprocal Rank (MRR):** Measures the ranking
  position of the first relevant result.
- **Answer Accuracy:** Measures whether generated answers
  match expected answers.
- **Citation Accuracy:** Measures whether cited excerpts
  support generated answers.

Answer accuracy and citation accuracy can be assessed manually.

Actual evaluation results should be recorded after testing
with labeled questions. No unverified performance metrics
are claimed.

## Security and Privacy

- API credentials are managed through environment variables.
- Document embeddings and FAISS retrieval run locally.
- Only retrieved excerpts and user questions are sent to
  Groq for answer generation.
- Document excerpts are treated as untrusted data.
- Evidence-based prompting helps reduce unsupported answers.
- Retrieved evidence is displayed for manual verification.

Sensitive or confidential documents should not be processed
without appropriate authorization and review of the API
provider's data-handling policies.

## Limitations

- Supports text-based PDFs; scanned documents require OCR.
- Groq inference requires an internet connection and API key.
- API usage is subject to provider rate limits and pricing.
- The retrieval threshold is a heuristic, not a calibrated
  confidence score.
- LLM-generated answers may contain inaccuracies.
- Prompt injection mitigation is not a complete security
  guarantee.
- Chat history is displayed, but questions are retrieved
  independently.
- The FAISS index is stored in memory.
- Documents must be indexed again when the collection changes.
- This is a portfolio prototype, not a production-ready
  enterprise deployment.

## Future Enhancements

- Hybrid keyword and semantic search
- Cross-encoder reranking
- Persistent vector database using Qdrant
- OCR support for scanned documents
- Conversational memory
- Automated citation validation
- FastAPI backend
- Docker containerization
- Cloud deployment
- User authentication and document access control

## Author

**Harini S**

M.Sc. Data Science
Vellore Institute of Technology

GitHub: https://github.com/Harini085

## Acknowledgements

- LangChain
- Groq
- Hugging Face
- Sentence Transformers
- FAISS
- Streamlit
- PyMuPDF



### Evaluation Results

The system was evaluated using fictional sample policy
documents and two labeled retrieval questions.

| Metric | Result |
|---|---|
| Hit Rate@4 | 1.000 (100%) |
| MRR@4 | 1.000 |
| Unit Tests Passed | 2/2 |
| Unit Test Pass Rate | 100% |
| Unit Test Execution Time | 3.74 seconds |
| Evaluation Questions | 2 |

Both evaluation questions retrieved the expected evidence
at rank 1.

These results demonstrate successful retrieval on a small
sample dataset. Further evaluation on larger and more
diverse document collections is required to establish
generalizable performance.

Answer accuracy and citation accuracy require separate
evaluation.
