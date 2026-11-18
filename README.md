# LangChain Developer Assistant

An AI-powered assistant for exploring LangChain concepts. The app combines a Streamlit chat interface, a local Chroma vector store for documentation retrieval, and an agent that can call tools to answer selected queries.

## Features

- **Retrieval-Augmented Generation (RAG)** — Split a local LangChain learning resource into chunks, create embeddings, and retrieve relevant context from ChromaDB.
- **Agent tool calling** — Exposes tools to search the local documentation, return the current date and time, and estimate token cost.
- **Prompt-injection filter** — Blocks inputs containing a small set of predefined suspicious phrases before they reach the agent.
- **Usage display** — Shows token counts and estimated cost for agent responses.
- **Streamlit chat interface** — Maintains chat history during the session and displays tools used.
- **RAG evaluation script** — Includes an evaluation script using RAGAs.

## Tech stack

- Python 3.11+
- Streamlit
- LangChain
- ChromaDB
- OpenAI-compatible API through OpenRouter
- RAGAs and datasets for evaluation

## Run locally

### 1. Clone the repository

```bash
git clone https://github.com/DaphineNakandi/langchain-dev-assistant.git
cd langchain-dev-assistant
```

### 2. Install dependencies

This project includes a `pyproject.toml` and `uv.lock`. If you use uv:

```bash
uv sync
```

Or create a virtual environment and install the project dependencies:

```bash
python -m venv .venv
```

Activate the environment, then run:

```bash
pip install -e ".[dev]"
```

### 3. Configure OpenRouter

Create a `.env` file in the project root:

```env
OPENROUTER_API_KEY=your_openrouter_api_key
```

Keep this key private and do not commit your `.env` file.

### 4. Build the local vector database

```bash
python build_vector_db.py
```

The script reads `data/langchain_basics.txt`, splits the content, creates embeddings through OpenRouter, and stores the vectors in `chroma_db/`.

### 5. Launch the assistant

```bash
streamlit run streamlit_app.py
```

## Evaluate the RAG pipeline

The repository includes `evaluate_rag.py` for running a RAGAs-based evaluation. Review the script and its evaluation dataset requirements before running it:

```bash
python evaluate_rag.py
```

## Project structure

```text
langchain-dev-assistant/
├── backend.py             # Agent, tools, retrieval and guardrail
├── streamlit_app.py       # Chat interface
├── prompts.py             # System prompt
├── build_vector_db.py     # Build ChromaDB from local text
├── evaluate_rag.py        # RAGAs evaluation
├── data/                  # Source learning material
├── chroma_db/             # Local vector database (generated)
├── pyproject.toml         # Dependencies and tool configuration
└── uv.lock                # Locked dependency versions
```

## Limitations

The prompt-injection filter is a simple phrase-based check and should not be treated as comprehensive protection. Token-cost figures are estimates based on the rate configured in the code; actual provider pricing may differ. The assistant's answers depend on the quality and coverage of the local knowledge source and the selected model.

## Author

Daphine Nakandi
