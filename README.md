# 📊 AI Data Analyst

> An end-to-end AI-powered data analysis application built with **FastAPI**, **LangGraph**, **Ollama (Mistral)**, and **Streamlit**. Upload any CSV dataset and instantly get automated analysis, interactive visualisations, natural-language insights, and a conversational Q&A interface — all running **100% locally** on your machine.

---

## 🎯 Project Overview

This project demonstrates how to build a **production-style AI engineering application** using modern open-source tools. It is designed to be:

- ✅ **Portfolio-ready** — clean architecture, real AI workflow
- ✅ **Beginner-friendly** — well-commented, modular, easy to understand
- ✅ **Interview-explainable** — every design decision has a clear rationale
- ✅ **Locally hosted** — no API keys, no cloud costs, works offline

---

## ✨ Features

| Feature | Description |
|---|---|
| 📁 Dataset Upload | Upload CSV files with validation and metadata extraction |
| 📊 Auto Analysis | Descriptive stats, correlation matrix, outlier detection, trends |
| 📉 Visualisations | Rule-based chart generation (histogram, bar, scatter, heatmap) |
| 🤖 AI Insights | Natural-language insights via Ollama Mistral |
| 💬 Q&A Chat | Ask questions about your data in plain English |
| 🔄 Chat History | Session-based conversation history |
| ⚡ Fallback Mode | Works without Ollama — stats + charts always available |
| ⏱️ Timing Metrics | Response time logged for analysis, charts, and LLM |

---

## 🏗️ Architecture

```mermaid
graph LR
    A[🖥️ Streamlit UI\nport 8501] -->|HTTP REST| B[⚡ FastAPI Backend\nport 8000]
    B --> C[🔄 LangGraph Workflow]
    C --> D[📊 Analysis Agent]
    C --> E[📉 Visualization Agent]
    C --> F[🤖 Q&A Agent]
    D --> G[Pandas / NumPy Tools]
    E --> H[Plotly Chart Tools]
    F --> I[Ollama Mistral\nport 11434]
    B --> J[💾 /data directory\nCSV + metadata JSON]
    B --> K[📝 /logs directory\nRotating logs]
```

### Component Responsibilities

| Component | Responsibility |
|---|---|
| `Streamlit` | UI, file upload, chart rendering, chat interface |
| `FastAPI` | REST API, routing, input validation, error handling |
| `LangGraph` | Multi-step agent workflow orchestration |
| `Analysis Agent` | Statistics, correlation, outlier detection |
| `Visualization Agent` | Rule-based Plotly chart generation |
| `Q&A Agent` | LLM prompting, insight generation, question answering |
| `Ollama/Mistral` | Local LLM inference (free, no API key) |

---

## 🔄 LangGraph Workflow Explained

### What is LangGraph?

LangGraph is a library for building **multi-step AI workflows** as directed graphs. Each step is a Python function (called a "node") that reads from and writes to a shared state dictionary.

Think of it like an assembly line: each station (node) does one job, then passes the product (state) to the next station.

### This Project's Workflow

```mermaid
graph LR
    S([START]) --> A
    A[📊 Analysis Node\nRuns stats tools] --> B
    B[📉 Visualization Node\nGenerates charts] --> C
    C[🤖 Q&A Node\nCalls Mistral LLM] --> E([END])

    style S fill:#4f46e5,color:#fff
    style E fill:#4f46e5,color:#fff
    style A fill:#7c3aed,color:#fff
    style B fill:#0891b2,color:#fff
    style C fill:#059669,color:#fff
```

### AgentState (Shared Memory)

```python
class AgentState(TypedDict):
    df: pd.DataFrame          # Input: uploaded dataset
    descriptive_stats: list   # Written by Analysis Node
    correlation_result: dict  # Written by Analysis Node
    charts: list              # Written by Visualization Node
    insights: str             # Written by Q&A Node
    ollama_available: bool    # Written by Q&A Node
```

### Why Linear (No Branching)?

For a data analysis pipeline, the steps are always the same — there's no condition that would cause skipping a step. Conditional routing would add complexity without value. **Simple workflows are easier to debug and explain.**

---

## 🛠️ How Tool Calling Works

Tools are plain Python functions that agents call to get specific data:

```
Agent wants correlation data
    → calls compute_correlation_matrix(df)
    → gets back a structured dict
    → writes it into AgentState
    → next agent can read it
```

This hybrid approach (Python for maths, LLM for language) is:
- **Faster** — numeric operations in NumPy/Pandas are 100x faster than in an LLM
- **More accurate** — no hallucinated statistics
- **More maintainable** — each tool is a separate, testable function

---

## 📁 Project Structure

```
agent/
│
├── app/
│   ├── main.py                    # FastAPI app entry point
│   ├── agents/
│   │   ├── analysis_agent.py      # Stats + correlation + outlier detection
│   │   ├── visualization_agent.py # Plotly chart generation
│   │   └── qa_agent.py            # LLM Q&A + fallback insights
│   ├── graph/
│   │   └── workflow.py            # LangGraph StateGraph (analyze→visualize→qa)
│   ├── services/
│   │   ├── data_service.py        # CSV upload, validation, storage
│   │   └── llm_service.py         # Ollama wrapper (LangChain ChatOllama)
│   ├── tools/
│   │   ├── pandas_tools.py        # DataFrame info, stats, value counts
│   │   ├── stats_tools.py         # Correlation, outliers, trends
│   │   └── chart_tools.py         # Rule-based Plotly chart generation
│   ├── api/
│   │   └── routes.py              # FastAPI route handlers
│   ├── models/
│   │   └── schemas.py             # Pydantic request/response models
│   ├── utils/
│   │   └── logger.py              # Rotating file + console logger
│   └── config/
│       └── settings.py            # Centralised config (python-dotenv)
│
├── frontend/
│   └── streamlit_app.py           # Full Streamlit UI
│
├── data/                          # Uploaded datasets (gitignored)
├── logs/                          # Application logs (gitignored)
├── sample_datasets/
│   └── sales_data.csv             # Sample 300-row sales dataset
│
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

---

## 🚀 Setup Instructions

### Prerequisites

- macOS Apple Silicon (M1/M2/M3/M4)
- Python 3.11+
- [Homebrew](https://brew.sh/) (optional but recommended)

---

### Step 1 — Install Ollama

```bash
# Install Ollama for Apple Silicon
curl -fsSL https://ollama.com/install.sh | sh

# Or via Homebrew
brew install ollama
```

### Step 2 — Pull the Mistral Model

```bash
ollama pull mistral
```

> This downloads ~4.1 GB. Mistral 7B runs efficiently on M4 with 16 GB RAM.

### Step 3 — Start Ollama

```bash
ollama serve
```

> Keep this running in a separate terminal. It listens on `http://localhost:11434`.

---

### Step 4 — Clone and Set Up the Project

```bash
# Navigate to the project
cd /path/to/agent

# Create virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### Step 5 — Configure Environment

```bash
cp .env.example .env
# Edit .env if needed (defaults work out of the box)
```

---

### Step 6 — Run the Backend

```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

Visit `http://localhost:8000/docs` for the interactive API documentation.

### Step 7 — Run the Frontend

Open a new terminal:

```bash
source .venv/bin/activate
streamlit run frontend/streamlit_app.py
```

Visit `http://localhost:8501` in your browser.

---

## 📡 API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/health` | App + Ollama status |
| `POST` | `/upload` | Upload CSV file |
| `POST` | `/analyze` | Run full LangGraph workflow |
| `POST` | `/chat` | Ask a question about the dataset |
| `GET` | `/docs` | Interactive Swagger UI |

---

## 💬 Example Questions

```
"Which column has the strongest correlation?"
"What are the key trends in this dataset?"
"Are there any anomalies or outliers I should know about?"
"Which product or category performs best?"
"Summarise this dataset in 3 bullet points."
"What is the distribution of sales across regions?"
"Which salesperson generates the most revenue?"
```

---

## ⚡ Fallback Mode (No Ollama)

If Ollama is not running, the app automatically:
- ✅ Allows dataset upload and preview
- ✅ Generates all statistics
- ✅ Generates all charts
- ⚠️ Replaces LLM insights with rule-based text summaries
- ⚠️ Chat Q&A returns a "start Ollama" message

This makes the app useful even without the AI layer active.

---

## 🔧 Why These Technology Choices? (Interview Answers)

### Why LangGraph?
> LangGraph provides a structured, explicit way to compose multi-step AI pipelines. It makes the workflow visual and auditable — you can see which node runs when and what state it produces. Compared to a raw function chain, it's easier to extend (add a new node) and easier to debug (inspect state between nodes).

### Why Local LLMs (Ollama + Mistral)?
> No API costs, no data privacy concerns, works completely offline, and runs efficiently on Apple Silicon via Ollama's Metal backend. For a portfolio project and real enterprise use cases involving sensitive data, local inference is often the right choice.

### Why Modular Agents?
> Single Responsibility Principle. Each agent does one thing: the Analysis Agent only does maths, the Visualization Agent only makes charts, the Q&A Agent only handles language. This makes each component independently testable, replaceable, and explainable.

### Why Rule-Based Chart Selection?
> Deterministic. Given the same DataFrame, we always produce the same charts. Having an LLM pick chart types adds latency and can produce inconsistent results. For standard analysis (histogram for numeric, bar for categorical), rules are faster and more reliable.

---

## 🔮 Future Improvements

- [ ] Support Excel (`.xlsx`) and JSON file uploads
- [ ] Add time-series analysis for date columns
- [ ] Export analysis report as PDF
- [ ] Add vector store (ChromaDB) for document Q&A
- [ ] Support multiple datasets and comparison
- [ ] Add user authentication
- [ ] Docker containerisation
- [ ] Deploy to Hugging Face Spaces or Railway

---

## 📸 Screenshots

> Dataset used: `employee_hr.csv` — 460 rows, 18 columns, with missing values, outliers, and duplicates.

### 1. Upload Tab — Dataset Preview & Column Info
![Upload tab showing employee_hr.csv uploaded with 460 rows, 18 columns, and column-level missing value breakdown](screenshot/image1.png)

### 2. Analysis Tab — Descriptive Statistics & AI Insights
![Analysis tab showing descriptive stats table and Mistral-generated AI insights about salary outliers and performance trends](screenshot/image2.png)

### 3. Charts Tab — Auto-Generated Visualisations
![Charts tab showing 7 auto-generated Plotly charts including age distribution, salary histogram, performance score distribution, and department bar chart](screenshot/image%203%20.png)

### 4. Chat Tab — Live Q&A with the Dataset
![Chat tab showing a multi-turn conversation — user asks about key trends and correlations, assistant responds with data-backed answers](screenshot/image4.png)

---

## 🤝 Contributing

Contributions are welcome! Please:
1. Fork the repository
2. Create a feature branch
3. Submit a pull request with a clear description

---

## 📄 License

MIT License — free to use, modify, and distribute.
