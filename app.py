from agno.agent import Agent
from agno.models.groq import Groq
from agno.knowledge.embedder.sentence_transformer import SentenceTransformerEmbedder
from agno.os import AgentOS
from agno.team import Team as _Team

class Team(_Team):
    def __init__(self, *args, **kwargs):
        self.custom_response_model = kwargs.pop('response_model', None)
        if self.custom_response_model:
            # Force prompt-based structured output to bypass Groq JSON mode + tools conflict
            schema_json = self.custom_response_model.model_json_schema()
            instruction = (
                f"IMPORTANT: Your final response MUST be a valid JSON object matching this exact schema: {schema_json}. "
                "Do NOT include markdown formatting, code blocks (```json), or any other text before or after the JSON object."
            )
            if 'instructions' in kwargs:
                kwargs['instructions'].append(instruction)
            else:
                kwargs['instructions'] = [instruction]
                
        # Explicitly disable AGNO's internal JSON mode which triggers Groq's tool incompatibility
        kwargs['use_json_mode'] = False
        
        super().__init__(*args, **kwargs)

import os
from dotenv import load_dotenv
from pathlib import Path

# Explicitly load from the local .env file
env_path = Path(__file__).parent / ".env"
load_dotenv(dotenv_path=env_path, override=True)

from agno.tools.arxiv import ArxivTools
from agno.tools.duckduckgo import DuckDuckGoTools
from agno.tools.hackernews import HackerNewsTools
from agno.tools.newspaper4k import Newspaper4kTools
from agno.tools.wikipedia import WikipediaTools
from agno.tools.x import XTools
from agno.tools.youtube import YouTubeTools
from agno.tools.reddit import RedditTools
from agno.tools.gmail import GmailTools
from agno.db.sqlite import SqliteDb
from agno.tools.local_file_system import LocalFileSystemTools
from agno.tools.function import Function
from dotenv import load_dotenv
from pathlib import Path
import os
import faiss
import json
import uuid
import numpy as np
from structured_output import ArticleResponse, ResearchResponse, RAGResponse, ErrorResponse, TeamResponse

# load the api keys into env
load_dotenv()

# define the dir to save research papers
dir_path = Path("./research_papers/")
dir_path.mkdir(exist_ok=True)

# define the dir to save the generated medium articles
target_dir = Path("./medium_articles/")
target_dir.mkdir(exist_ok=True)

# Create exactly ONE model instance for all agents, teams, orchestrators, and sub-agents
model = Groq(
    id="llama-3.3-70b-versatile",
    api_key=os.getenv("GROQ_API_KEY")
)

# define embedding model for future RAG and Knowledge Base usage
embedder = SentenceTransformerEmbedder(id="all-MiniLM-L6-v2")

# ======================== FAISS Configuration ========================
# AGNO delegates FAISS vector store management to the native faiss library.
# We configure the index globally so future modules (Knowledge Base, RAG) can reuse it.

FAISS_DIMENSION = 384  # all-MiniLM-L6-v2 outputs 384 dimensions
FAISS_INDEX_PATH = "faiss_index.bin"

# Initialize or load FAISS index
if os.path.exists(FAISS_INDEX_PATH):
    faiss_index = faiss.read_index(FAISS_INDEX_PATH)
else:
    # Initialize a flat L2 distance index for exact similarity search
    faiss_index = faiss.IndexFlatL2(FAISS_DIMENSION)
    faiss.write_index(faiss_index, FAISS_INDEX_PATH)

# ======================== FAISS Knowledge Base ========================
# Since AGNO delegates FAISS to native implementation, we implement the recommended pattern
# of pairing the FAISS index with a persistent metadata store.

class FaissKnowledgeBase:
    def __init__(self, index, embedder, index_path, metadata_path="faiss_metadata.json"):
        self.index = index
        self.embedder = embedder
        self.index_path = index_path
        self.metadata_path = metadata_path
        self.metadata = self.load_metadata()

    def load_metadata(self):
        if os.path.exists(self.metadata_path):
            with open(self.metadata_path, "r", encoding="utf-8") as f:
                return json.load(f)
        return {}

    def save_metadata(self):
        with open(self.metadata_path, "w", encoding="utf-8") as f:
            json.dump(self.metadata, f, indent=4)

    def persist(self):
        faiss.write_index(self.index, self.index_path)
        self.save_metadata()

    def _chunk_text(self, text, chunk_size=1000, overlap=200):
        chunks = []
        start = 0
        while start < len(text):
            end = min(start + chunk_size, len(text))
            chunks.append(text[start:end])
            start += chunk_size - overlap
        return chunks

    def ingest(self, file_path: str):
        file_path_obj = Path(file_path)
        if not file_path_obj.exists():
            raise FileNotFoundError(f"File {file_path} not found.")

        # 1. Read document
        text = ""
        ext = file_path_obj.suffix.lower()
        if ext in [".txt", ".md"]:
            with open(file_path_obj, "r", encoding="utf-8") as f:
                text = f.read()
        elif ext == ".pdf":
            try:
                import pypdf
                with open(file_path_obj, "rb") as f:
                    reader = pypdf.PdfReader(f)
                    text = "\n".join(page.extract_text() for page in reader.pages if page.extract_text())
            except ImportError:
                raise ImportError("pypdf is required for PDF ingestion. Please install it.")
        else:
            raise ValueError(f"Unsupported file type: {ext}")

        if not text.strip():
            return

        # 2. Chunking
        chunks = self._chunk_text(text)
        doc_id = str(uuid.uuid4())
        filename = file_path_obj.name

        # 3. Embedding and Storing
        for i, chunk in enumerate(chunks):
            chunk_id = f"{doc_id}_chunk_{i}"
            
            # Use AGNO embedder
            vector = self.embedder.get_embedding(chunk)
            vector_np = np.array([vector], dtype=np.float32)
            
            # The ID in FAISS IndexFlatL2 is just the sequential index where it's inserted.
            current_faiss_id = self.index.ntotal
            self.index.add(vector_np)
            
            # 4. Store Metadata
            self.metadata[str(current_faiss_id)] = {
                "document_id": doc_id,
                "filename": filename,
                "chunk_id": chunk_id,
                "source": str(file_path_obj),
                "chunk_text": chunk
            }

        # 5. Persist both FAISS index and Metadata
        self.persist()

    def search(self, query: str, top_k: int = 5):
        if self.index.ntotal == 0:
            return []

        # 1. Embed query
        query_vector = self.embedder.get_embedding(query)
        query_np = np.array([query_vector], dtype=np.float32)

        # 2. Search FAISS
        D, I = self.index.search(query_np, top_k)

        results = []
        for dist, idx in zip(D[0], I[0]):
            if idx == -1:
                continue
            
            str_idx = str(idx)
            if str_idx in self.metadata:
                meta = self.metadata[str_idx]
                results.append({
                    "score": float(dist),
                    "chunk_text": meta["chunk_text"],
                    "source": meta["source"],
                    "filename": meta["filename"]
                })
        return results

knowledge_base = FaissKnowledgeBase(faiss_index, embedder, FAISS_INDEX_PATH)

def search_local_knowledge_base(query: str, top_k: int = 5) -> str:
    """Search the local knowledge base (RAG) for internal documents, PDFs, and notes related to the query.
    
    Args:
        query (str): The search query to look up.
        top_k (int): The number of top relevant chunks to retrieve.
    
    Returns:
        str: Context from local documents or a message indicating nothing was found.
    """
    results = knowledge_base.search(query, top_k)
    if not results:
        return "No relevant local documents found. Please use other research tools."
    
    context_blocks = []
    for r in results:
        context_blocks.append(f"Source: {r['filename']} (Score: {r['score']:.4f})\n{r['chunk_text']}")
        
    return "\n\n---\n\n".join(context_blocks)

# ======================== Tool Schema Pre-processing ========================
# CRITICAL: AGNO's Function.process_entrypoint() reads Python type hints and
# docstrings to build the JSON schema sent to Groq's function-calling API.
# If it is not called, the schema remains the empty default:
#   {'type': 'object', 'properties': {}, 'required': []}
# Groq then fails with "Failed to call a function" because the model generates
# arguments the schema says don't exist.
# We call process_entrypoint() explicitly here — before any tool is used.

# 1. Build LocalFileSystemTools and process every function's schema
_local_fs_tools = LocalFileSystemTools(target_directory=target_dir, default_extension="md")
for _fn in _local_fs_tools.functions.values():
    _fn.process_entrypoint()

# 2. Wrap the custom RAG callable as a proper Function and process its schema
_rag_function = Function(name="search_local_knowledge_base", entrypoint=search_local_knowledge_base)
_rag_function.process_entrypoint()

# Assembled tool list — all schemas are now correct
_team_tools = [_local_fs_tools, _rag_function]

# ============================================================================

# create db for the team leader
db = SqliteDb(
    session_table="agent_sessions",
    db_file="memory.db"
)

# ============================= Agents===========================================

# define my sub agents/ members

# define the arxiv research agent
arxiv_research_agent = Agent(
    id="archive-research-agent",
    name="Archive Research Agent",
    model=model,
    role="Arxiv Research Assistant",
    instructions=["You are a research assistant that gathers research papers from Arxiv",
                  "Use the available tools to search for research papers, authors and topics as per user's request",
                  "Summarize your findings clearly and concisely"],
    tools=[ArxivTools(download_dir=dir_path)],
    add_datetime_to_context=True
)


# define the web search agent 
web_search_agent = Agent(
    id="web-search-agent",
    name="Web Search Agent",
    role="Web Research Assistant",
    model=model,
    instructions=["You are a research assistant that gathers information from the web",
                  "Use the available tools to search for articles, summaries and other important material based on the topic the user requested about",
                  "Summarize your findings along with the resource links"],
    add_datetime_to_context=True,
    tools=[DuckDuckGoTools()]
)


# define the hackernews research agent
hackernews_research_agent = Agent(
    id="hackernews-research-agent",
    name="HeckerNews Research Agent",
    model=model,
    role="HackerNews Research Assistant",
    instructions=["You are an expert research assistant that can access HackerNews",
                  "Get relevant information for the recent topics, and get information about the articles for the topic user requested for",
                  "Summarize your findings in proper format"],
    add_datetime_to_context=True,
    tools=[HackerNewsTools()]
)


# define the news article research agent
news_article_research_agent = Agent(
    id="news-article-research-agent",
    name="News Article Research Agent",
    model=model,
    role="News Article Research Agent",
    instructions=["You are a research assistant that can read the contents of articles",
                  "Whenever an url is provided you can read the content of the article and can also get its data",
                  "Using the available tools search for articles and summarize them and gather relevant information"],
    add_datetime_to_context=True,
    tools=[Newspaper4kTools(include_summary=True)]
)


# define the wikipedia tool
wikipedia_research_agent = Agent(
    id="wikipedia-research-agent",
    name="Wikipedia Research Agent",
    role="Wikipedia Research Assistant",
    model=model,
    instructions=["You are a research assistant that gathers information from Wikipedia based on the input topic",
                  "You have the capability to search for articles and gather its content",
                  "Summarize the findings and mention the appropriate resources and references in your output"],
    add_datetime_to_context=True,
    tools=[WikipediaTools()]
)


# define the x research agent
x_research_agent = Agent(
    id="x-research-agent",
    name="X Research Agent",
    role="X(formerly twitter) Research Assistant",
    model=model,
    instructions=["You are a research assistant that gathers information from X (formerly twitter)",
                  "You have the ability to search for posts and gather relevant information",
                  "Do include the metrics information for the post",
                  "Summarize your research in clear and concised manner"],
    add_datetime_to_context=True,
    tools=[XTools(include_post_metrics=True,
                  wait_on_rate_limit=True,
                  include_tools=["search_posts"])]
)


# youtube research agent
youtube_research_agent = Agent(
    id="youtube-research-agent",
    name="Youtube Research Agent",
    model=model,
    role="Youtube Research Assistant",
    instructions=["You are a research assistant that gathers information from Youtube",
                  "You have the capability to read youtube video transcripts and summarize them",
                  "You can also read metadata related to youtube videos",
                  "you can also fetch timestamps of a particular video",
                  "summarize the transcripts in clear and concised manner"],
    add_datetime_to_context=True,
    tools=[YouTubeTools()]
)


# reddit research agent
reddit_research_agent = Agent(
    id="reddit-research-agent",
    name="Reddit Research Agent",
    model=model,
    role="Reddit Research Assistant",
    instructions=["you are a research assistant that gathers information from Reddit",
                  "You have access to read posts and also gather data for subreddits",
                  "you can also gather the latest posts from reddit"],
    add_datetime_to_context=True,
    tools=[RedditTools()]
)


# gmail agent
gmail_agent = Agent(
    id="gmail-agent",
    name="Gmail Agent",
    role="Manages mails through Gmail",
    instructions=["You are a helpful agent that can draft messages using gmail",
                  "you have the capability to draft mails, read mails and send mails whenever requested by the user",
                  "you have the capability to search for mails and read them",
                  "make sure to always confirm the drafted before sending it to the mail id",
                  "make sure to write the mails in proper format including a relevant subject line"],
    model=model,
    add_datetime_to_context=True,
    tools=[GmailTools()]
)


# ======================== Team =================================


medium_article_team = Team(
    id="medium-article-creation-team",
    name="Medium Article Creation Team",
    role="Team Leader which manages research and content creation",
    session_state={
        "current_article_topic": None,
        "current_research_topic": None,
        "generated_article_filename": None,
        "draft_status": "Not Started",
        "selected_research_sources": [],
        "last_generated_article": None,
        "user_preferences": {}
    },
    db=db,
    response_model=TeamResponse,
    members=[arxiv_research_agent,
             web_search_agent,
             hackernews_research_agent,
             news_article_research_agent,
             wikipedia_research_agent,
             x_research_agent,
             youtube_research_agent,
             reddit_research_agent,
             gmail_agent],
    model=model,
    instructions=["You are a team leader managing multiple sub agents in your team",
                  "CRITICAL: When returning JSON responses, you MUST use double quotes for strings, e.g. {\"key\": \"value\"}. DO NOT use single quotes.",
                  "CRITICAL: You MUST use the proper JSON tool calling API when calling functions. DO NOT output <function> XML tags.",
                  "You have access to agents which can do research based on the topic on various sources such as arxiv, X(formerly twitter), youtube, reddit, wikipedia, hackernews, newspaper articles, web search using google search and duckduckgo search",
                  "you also have the capability to read and write emails",
                  "You also have access to a local knowledge base (RAG). Use it when the user queries about your internal documents.",
                  "your task is to understand the topic given by the user and fetch relevant research information using your team members",
                  "once you have enough research material, your primary task is to create medium(platform) styled articles",
                  "for checking how articles are written on medium you can use the article research agent",
                  "once you have created the medium article, show the user the final draft",
                  "only when the user confirms the draft, save it to the filesystem in a markdown format as a .md file using the filename suggested by user",
                  "if the user does not give a filename, then use a self created name based on the topic on which the article was created"],
    add_datetime_to_context=True,
    add_history_to_context=True,
    read_chat_history=True,
    num_history_runs=10,
    tools=_team_tools,
    stream=False,
    markdown=True
)

# ======================== AgentOS ============================

agent_os = AgentOS(
    id="medium-article-os",
    name="Medium Article Generator OS",
    description="An Agent that conducts research of latest tech topics across multiple platforms and generates medium articles based on its findings",
    teams=[medium_article_team]
)


# create a fastapi app
app = agent_os.get_app()

if __name__ == "__main__":
    agent_os.serve(
        app="app:app",
    )