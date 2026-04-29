# RAG-Based LLM Cost Optimizer

A prompt optimization system that uses Retrieval-Augmented Generation (RAG) to reduce LLM token usage and cost. It compresses your prompts, sends both the original and optimized versions to Google Gemini, and presents a side-by-side comparison of token counts, dollar costs, and response quality.

Built with Python, Streamlit, and Google Gemini (free tier — no credit card required).

---

## How It Works

The application runs a multi-step optimization pipeline on every prompt:

```
User prompt
    |
    v
[1] Strip filler words     ("Could you please..." becomes "Explain...")
    |
    v
[2] RAG retrieval           (if a document is uploaded: find the 3 most relevant paragraphs)
    |
    v
[3] AI compression          (use Gemini to compress the prompt further)
    |
    v
[4] Dual API call           (send BOTH the original and optimized prompts to Gemini)
    |
    v
[5] Cost report             (display token counts, costs, savings %, and both responses)
```

---

## Project Structure

```
llm-cost-optimizer/
|
|-- app.py                  Main application entry point (Streamlit UI)
|
|-- pipeline/               Core pipeline logic
|   |-- __init__.py         Package initializer
|   |-- chunker.py          Splits documents into chunks (~250 tokens each)
|   |-- retriever.py        Retrieves the most relevant chunks for a given query
|   |-- optimizer.py        Applies three prompt optimization strategies
|   |-- llm_client.py       Sends prompts to the Gemini API and collects responses
|   |-- metrics.py          Counts tokens, calculates costs, builds the comparison report
|
|-- utils/
|   |-- __init__.py         Package initializer
|   |-- helpers.py          Utility functions (file reading, number formatting)
|
|-- sample_docs/
|   |-- sample.txt          Sample document about ML and Transformers (for testing)
|
|-- requirements.txt        Python dependencies
|-- .env.example            Template for the API key configuration file
|-- .gitignore              Files excluded from version control
|-- README.md               This file
```

---

## Prerequisites

- Python 3.9 or later
- A Google Gemini API key (free tier)

---

## Setup

### 1. Obtain a Gemini API Key

1. Navigate to [Google AI Studio](https://aistudio.google.com/app/apikey).
2. Sign in with a Google account.
3. Click **Create API Key**.
4. Copy the generated key (it begins with `AIza...`).

The free tier provides 15 requests per minute and 1 million tokens per minute. No credit card or billing setup is required.

### 2. Clone or Download the Project

```bash
git clone <your-repo-url>
cd llm-cost-optimizer
```

Alternatively, download the repository as a ZIP archive and extract it.

### 3. Configure the API Key

1. Copy the example environment file:
   ```bash
   cp .env.example .env
   ```
   On Windows (PowerShell):
   ```powershell
   Copy-Item .env.example .env
   ```
2. Open `.env` in a text editor and replace the placeholder value:
   ```
   GEMINI_API_KEY=AIzaSyAbcdefghijklmnop123456789
   ```
3. Save the file.

> **Important:** Do not commit the `.env` file to version control. It is already listed in `.gitignore`.

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

This installs the following libraries:

| Library | Purpose |
|---------|---------|
| `google-generativeai` | Google Gemini API client |
| `streamlit` | Web application framework |
| `sentence-transformers` | Text embedding model for semantic search |
| `scikit-learn` | Cosine similarity computation |
| `numpy` | Numerical operations |
| `tiktoken` | Token counting |
| `python-dotenv` | Environment variable loading |

Note: The first run will download the `all-MiniLM-L6-v2` embedding model (~90 MB). Subsequent runs use the cached version.

### 5. Run the Application

```bash
streamlit run app.py
```

The application will open automatically at `http://localhost:8501`.

---

## Usage

1. Enter a prompt in the text area on the left panel.
2. Optionally upload a `.txt` document to enable RAG-based context retrieval.
3. Click **Optimize & Compare**.
4. Review the results on the right panel:
   - **Section 1** — Original and optimized prompts displayed side by side.
   - **Section 2** — Savings summary: token reduction percentage, tokens saved, and cost savings.
   - **Section 3** — Both AI responses for quality comparison.
   - **Section 4** — Full data breakdown in JSON format (expandable).

### Example Prompt for Testing

Paste the following verbose prompt and upload `sample_docs/sample.txt`:

```
Could you please explain to me in comprehensive detail exactly how the
attention mechanism works in transformer architecture, and why it was
such an important breakthrough in natural language processing?
```

Expected results:
- Prompt compressed to approximately 60-70% of the original token count.
- Both responses displayed side by side with comparable quality.
- Token and cost savings shown in the metrics panel.

---

## Understanding the Results

### Token Reduction Percentage

Measures how much shorter the optimized prompt is relative to the original.

| Range | Interpretation |
|-------|---------------|
| 30% or more | Excellent — the original had significant redundancy |
| 10-30% | Good — meaningful savings achieved |
| Below 10% | The original was already concise |

### Cost Savings

The per-request savings appear small (e.g., $0.000045), but scale significantly:

| Daily volume | Per-request savings | Annual savings |
|-------------|-------------------|---------------|
| 1,000 requests | $0.000045 | ~$16 |
| 100,000 requests | $0.000045 | ~$1,642 |

### Response Quality

Both responses use the same model (`gemini-1.5-flash`). The optimized prompt typically produces responses of comparable quality at lower cost.

---

## Troubleshooting

| Issue | Resolution |
|-------|-----------|
| `ModuleNotFoundError` | Run `pip install -r requirements.txt` |
| Invalid API key error | Verify the key in `.env` has no surrounding quotes or spaces |
| Rate limit error | Wait 60 seconds (free tier allows 15 requests per minute) |
| No results after clicking the button | Ensure a prompt is entered and the API key is configured |
| Slow first run | The embedding model (~90 MB) downloads once on first use |
| `.env` file not detected | Ensure the file is named exactly `.env`, not `.env.txt` |

---

## Architecture Overview

```
app.py (Streamlit UI)
  |
  |-- helpers.read_uploaded_file()     Read .txt upload
  |-- chunker.chunk_document()         Split document into chunks
  |-- retriever.retrieve_relevant()    Find top-3 relevant chunks (RAG)
  |-- optimizer.optimize_prompt()      Apply 3-stage optimization
  |     |-- Strategy C: Regex filler removal (free, instant)
  |     |-- Strategy A: Context filtering (free, string building)
  |     |-- Strategy B: Gemini AI compression (1 small API call)
  |-- llm_client.run_both()            Call Gemini twice (original + optimized)
  |-- metrics.build_comparison()       Compute tokens, costs, savings
  |
  v
  Display results in 4-section dashboard
```

---

## Technologies Used

| Technology | Role |
|-----------|------|
| Python 3 | Core language |
| Streamlit | Web UI framework |
| Google Gemini (gemini-1.5-flash) | LLM for prompt compression and response generation |
| Sentence-Transformers (all-MiniLM-L6-v2) | Text embeddings for semantic similarity |
| scikit-learn | Cosine similarity computation |
| tiktoken | Offline token counting |

---

## License

This project is provided as-is for educational and portfolio purposes.
