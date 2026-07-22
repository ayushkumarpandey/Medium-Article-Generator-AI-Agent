# ✍️ Medium Article Generator AI

An autonomous, multi-agent research and content creation platform built with the **AGNO Multi-Agent Framework** (formerly Phidata) and powered by **Groq (`llama-3.3-70b-versatile`)**. 

The system automates the complete lifecycle of technical writing: conducting multi-source web and academic research across 9 specialized sub-agents, querying internal knowledge bases via local RAG (FAISS), and generating structured, publication-ready Medium articles formatted in Markdown.

---

## ✨ Key Features

- **🤖 9 Specialized Sub-Agent Swarm**:
  - 📄 **Arxiv Agent**: Researches and downloads academic papers to `research_papers/`.
  - 🌐 **Web Search Agent**: Searches the live web using DuckDuckGo.
  - 📰 **HackerNews Agent**: Pulls recent stories and tech community discussions.
  - 📖 **News Article Agent**: Scrapes and parses body text from web URLs via `Newspaper4k`.
  - 📚 **Wikipedia Agent**: Retrieves encyclopedic background, facts, and references.
  - 🐦 **X (Twitter) Agent**: Gathers posts and social metrics from X/Twitter.
  - 🎥 **YouTube Agent**: Extracts transcripts, timestamps, and video metadata.
  - 🤖 **Reddit Agent**: Gathers insights and discussions across subreddits.
  - ✉️ **Gmail Agent**: Manages email drafts and notifications.
- **🧠 Local RAG & Vector Store**: Custom `FaissKnowledgeBase` utilizing native `faiss` L2 index and `SentenceTransformerEmbedder` (`all-MiniLM-L6-v2`) for local document ingestion (PDF, TXT, MD).
- **📋 Rigid Pydantic Schemas**: Guarantees structured output models (`ArticleResponse`, `ResearchResponse`, `RAGResponse`, `ErrorResponse`).
- **🎨 Modern Web UI**: Built using **Streamlit** featuring session management, drag-and-drop document upload, research-only toggle mode, and single-click markdown downloads.
---

## 🛠️ Tech Stack

| Category | Technology / Library | Description / Usage |
| :--- | :--- | :--- |
| **Agentic Framework** | **AGNO** (`agno>=2.2.1`) | Multi-agent orchestrator, Team lead & AgentOS engine |
| **LLM Provider** | **Groq** (`llama-3.3-70b-versatile`) | High-speed LLM inference engine for all agents |
| **Frontend UI** | **Streamlit** (`streamlit>=1.40.0`) | Interactive chat UI, document uploader & article downloader |
| **Backend API** | **FastAPI** & **Uvicorn** (`fastapi[standard]>=0.120.0`) | RESTful server exposed via `agent_os.get_app()` |
| **Vector Database & RAG** | **FAISS** (`faiss-cpu>=1.7.4`) | FlatL2 exact vector similarity search index |
| **Embedding Model** | **Sentence Transformers** (`all-MiniLM-L6-v2`) | 384-dimensional local dense embeddings |
| **Structured Output** | **Pydantic** (`pydantic>=2.0.0`) | Data schema validation & LLM response formatting |
| **Database & Memory** | **SQLite** (`sqlalchemy>=2.0.0`) | Session state persistence & chat history storage (`memory.db`) |
| **Academic & Web Tools** | **Arxiv**, **DuckDuckGo**, **HackerNews** | Paper downloads, web search & developer discussions |
| **Content Scraping** | **Newspaper4k**, **Wikipedia**, **YouTube Transcript** | Scraping web articles, encyclopedia facts & video transcripts |
| **Social Media Tools** | **Tweepy (X)**, **PRAW (Reddit)** | Social post search & engagement metrics collection |
| **Email Tools** | **Google API Client (Gmail)** | Reading, searching, and drafting emails |
| **Document Processing** | **PyPDF** (`pypdf>=6.1.3`) | Text extraction from PDF documents |
| **Package Manager** | **uv** / **pip** | Dependency locking & environment management (`uv.lock`) |

---

## 🏗️ System Architecture

```
                     +---------------------------------------+
                     |    Streamlit Web App / FastAPI UI     |
                     +-------------------|-------------------+
                                         |
                                         v
                     +---------------------------------------+
                     |  Medium Article Team Lead (Orchestrator)|
                     |   (Custom Team Class with Pydantic)   |
                     +-------------------|-------------------+
                                         |
     +-----------------------------------+-----------------------------------+
     |                                   |                                   |
     v                                   v                                   v
+-----------------------+     +-----------------------+     +-----------------------+
|  Academic & Web Swarm |     |  Social & Video Swarm |     |  Local Knowledge Base |
| - Arxiv Agent         |     | - X (Twitter) Agent   |     | - FAISS FlatL2 Index  |
| - Web Search (DDG)    |     | - YouTube Agent       |     | - SentenceTransformer |
| - HackerNews Agent    |     | - Reddit Agent        |     | - Document Ingestion  |
| - Newspaper4k Agent   |     | - Gmail Agent         |     |   (PDF, TXT, MD)      |
| - Wikipedia Agent     |     +-----------------------+     +-----------------------+
+-----------------------+
```

---

## 📁 Repository Structure

```
medium-article-generator/
├── app.py                      # Core backend, AgentOS, FAISS & Team definitions
├── streamlit_app.py            # Streamlit web interface
├── structured_output.py        # Pydantic schemas for LLM responses
├── main.py                     # Entry point boilerplate script
├── pyproject.toml              # Project dependencies and metadata
├── memory.db                   # SQLite database for storing session history
├── faiss_index.bin             # Persisted FAISS vector index
├── faiss_metadata.json         # Metadata store mapping vector IDs to chunks
├── .env                        # API keys configuration
├── medium_articles/            # Generated Markdown articles output directory
└── research_papers/            # Downloaded Arxiv PDF papers directory
```

---

## 🚀 Getting Started

### 1. Prerequisites
- **Python 3.11+**
- **Groq API Key**: Obtain a key from [Groq Console](https://console.groq.com/).

### 2. Environment Setup

Clone the repository and navigate into the project directory:
```bash
git clone https://github.com/your-username/medium-article-generator.git
cd medium-article-generator
```

Create a `.env` file in the root directory and add your API keys:
```env
GROQ_API_KEY=your_groq_api_key_here
```

### 3. Installation

Using `uv` (recommended):
```bash
uv sync
```

Or using standard `pip`:
```bash
python -m venv .venv
# On Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# On Linux/macOS:
source .venv/bin/activate

pip install -r pyproject.toml
```

---

## 🏃 Running the Application

### Option A: Streamlit Web UI (Recommended)
Launch the interactive web application:

Using `uv`:
```bash
uv run streamlit run streamlit_app.py
```

Using standard Python:
```bash
streamlit run streamlit_app.py
```

Open your browser at `http://localhost:8501`.

### Option B: AgentOS / FastAPI Backend
To serve the multi-agent system as a REST API server:

```bash
python app.py
```

---

## 🛠️ Data Contracts & Output Formats

All agent outputs follow Pydantic schemas defined in [structured_output.py](file:///e:/Placement_Projects/medium-article-generator-main/structured_output.py):

- **ArticleResponse**: Formatted Medium article with title, subtitle, markdown body, keywords, references, and timestamps.
- **ResearchResponse**: Research summary with key points and sources.
- **RAGResponse**: Context retrieved from local uploaded documents with similarity scores.
- **ErrorResponse**: Standardized diagnostic output in case of failure.

---

## 📄 License

This project is open-source under the [MIT License](LICENSE).

---

## 👤 Author

Developed by **Ayush Kumar Pandey**.

