import streamlit as st
import os
import uuid
import types
from pathlib import Path

# Import the existing AGNO backend components
from app import medium_article_team, knowledge_base
from structured_output import ArticleResponse, ResearchResponse, RAGResponse, ErrorResponse

# Page Configuration
st.set_page_config(page_title="Medium Article Generator AI", page_icon="✍️", layout="wide")

# Initialize Session State
if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())
if "user_id" not in st.session_state:
    st.session_state.user_id = "streamlit_user"
if "messages" not in st.session_state:
    st.session_state.messages = []
if "generated_article" not in st.session_state:
    st.session_state.generated_article = None

# Sidebar Configuration
with st.sidebar:
    st.title("⚙️ Settings & Controls")
    
    st.info(f"**User ID:** {st.session_state.user_id}\n\n**Session ID:** {st.session_state.session_id[:8]}...")
    
    # Session Management
    if st.button("New Chat", use_container_width=True):
        st.session_state.messages = []
        st.session_state.session_id = str(uuid.uuid4())
        st.session_state.generated_article = None
        st.rerun()


    st.markdown("---")
    st.subheader("🔍 Mode")
    research_mode = st.checkbox("Research Only", help="If enabled, the AI will only perform research and will not generate a full article.", value=False)
    
    st.markdown("---")
    st.subheader("📚 Upload Knowledge")
    st.write("Ingest local documents into the Knowledge Base (FAISS).")
    uploaded_file = st.file_uploader("Upload PDF, TXT, or MD", type=["pdf", "txt", "md"])
    
    if uploaded_file is not None:
        if st.button("Ingest Document"):
            with st.spinner("Ingesting document..."):
                try:
                    # Save uploaded file temporarily for ingestion
                    temp_dir = Path("temp_uploads")
                    temp_dir.mkdir(exist_ok=True)
                    temp_path = temp_dir / uploaded_file.name
                    with open(temp_path, "wb") as f:
                        f.write(uploaded_file.getbuffer())
                    
                    # Use existing knowledge_base object to ingest
                    knowledge_base.ingest(str(temp_path))
                    st.success(f"Successfully ingested '{uploaded_file.name}'!")
                    
                    # Clean up temporary file
                    os.remove(temp_path)
                except Exception as e:
                    st.error(f"Error ingesting file: {str(e)}")

# Main Layout
st.title("✍️ Medium Article Generator AI")
st.markdown("Enter a topic to generate a comprehensive Medium article using advanced web research and your local knowledge base.")

# Render Chat History
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# Chat Input & Processing
if prompt := st.chat_input("Enter a topic or ask a question..."):
    # Append user message
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Process AI Response
    with st.chat_message("assistant"):
        with st.status("🧠 Processing request...", expanded=True) as status:
            st.write("Initializing Agents...")
            
            # Format prompt based on selected mode
            final_prompt = prompt
            if research_mode:
                final_prompt = f"[Research Mode Enabled: Do NOT write a Medium article. Just research and provide a ResearchResponse or RAGResponse.]\n{prompt}"
            
            try:
                st.write("Consulting knowledge base and external sources...")
                
                # Execute the exact same backend logic as the CLI
                response = medium_article_team.run(
                    final_prompt,
                    user_id=st.session_state.user_id,
                    session_id=st.session_state.session_id
                )
                
                # team.run() returns TeamRunOutput directly (stream=False on Team)
                content = response.content
                
                # Parse JSON if the response is a string due to manual JSON prompting bypass
                if isinstance(content, str):
                    from structured_output import TeamResponse, ErrorResponse
                    clean_content = content.strip()
                    lower_content = clean_content.lower()
                    
                    # Detect provider errors before attempting JSON parsing
                    provider_error = None
                    if "error code: 400" in lower_content or "model_decommissioned" in lower_content:
                        provider_error = "Model decommissioned or invalid model specified."
                    elif "invalid_request_error" in lower_content:
                        provider_error = "Invalid request sent to the provider."
                    elif "authentication" in lower_content or "error code: 401" in lower_content:
                        provider_error = "Authentication failed. Please check your API keys."
                    elif "rate limit" in lower_content or "error code: 429" in lower_content:
                        provider_error = "Rate limit exceeded. Please try again later."
                        
                    if provider_error:
                        content = TeamResponse(
                            error=ErrorResponse(
                                error="Provider Error",
                                details=f"{provider_error}\n\nRaw Response: {clean_content}"
                            )
                        )
                    else:
                        if clean_content.startswith("```json"):
                            clean_content = clean_content.split("```json", 1)[1]
                            if "```" in clean_content:
                                clean_content = clean_content.rsplit("```", 1)[0]
                        elif clean_content.startswith("```"):
                            clean_content = clean_content.split("```", 1)[1]
                            if "```" in clean_content:
                                clean_content = clean_content.rsplit("```", 1)[0]
                                
                        try:
                            parsed = TeamResponse.model_validate_json(clean_content.strip())
                            content = parsed
                        except Exception as e_json:
                            try:
                                import ast
                                dict_content = ast.literal_eval(clean_content.strip())
                                parsed = TeamResponse(**dict_content)
                                content = parsed
                            except Exception as e_ast:
                                print(f"Failed to parse TeamResponse JSON and dict: {e_ast}")
                                content = TeamResponse(
                                    error=ErrorResponse(
                                        error="Malformed JSON Response",
                                        details=f"Failed to parse TeamResponse JSON: {e_json}\n\nRaw Response: {clean_content}"
                                    )
                                )

                # Unwrap TeamResponse if it was successfully parsed or returned natively
                if content.__class__.__name__ == 'TeamResponse':
                    if content.article:
                        content = content.article
                    elif content.research:
                        content = content.research
                    elif content.rag:
                        content = content.rag
                    elif content.error:
                        content = content.error
                
                status.update(label="✅ Processing complete!", state="complete", expanded=False)
                
                # Render UI based on Structured Output Pydantic Model
                if isinstance(content, ArticleResponse):
                    st.session_state.generated_article = content.article_markdown
                    
                    st.header(content.title)
                    if content.subtitle:
                        st.subheader(content.subtitle)
                    
                    st.write(f"**Keywords:** {', '.join(content.keywords)}")
                    st.markdown("---")
                    st.markdown(content.article_markdown)
                    st.markdown("---")
                    
                    if content.references:
                        st.write("**References:**")
                        for ref in content.references:
                            st.write(f"- {ref}")
                            
                    response_text = f"**Generated Article:** {content.title}"
                    
                elif isinstance(content, ResearchResponse):
                    st.subheader(f"Research: {content.topic}")
                    st.markdown(content.research_summary)
                    
                    st.markdown("**Key Points:**")
                    for pt in content.important_points:
                        st.write(f"- {pt}")
                        
                    st.markdown("**Sources:**")
                    for src in content.sources:
                        st.write(f"- {src}")
                    
                    response_text = f"**Completed research on:** {content.topic}"
                    
                elif isinstance(content, RAGResponse):
                    st.subheader("Knowledge Base Retrieval")
                    st.markdown(content.context_used)
                    st.write("**Retrieved Documents:**", ", ".join(content.retrieved_documents))
                    
                    response_text = "Retrieved context from local knowledge base."
                    
                elif isinstance(content, ErrorResponse):
                    st.error(f"**{content.error}**\n\n{content.details}")
                    response_text = f"**Error:** {content.error}"
                    
                else:
                    # Fallback if raw text is returned
                    st.markdown(str(content))
                    response_text = str(content)
                
                # Append a concise summary of the AI's action to the visual chat history
                st.session_state.messages.append({"role": "assistant", "content": response_text})

            except Exception as e:
                status.update(label="❌ Error occurred", state="error", expanded=True)
                st.error(f"Execution Error: {str(e)}")

# Download Section (Renders outside the chat loop if an article exists in session)
if st.session_state.generated_article:
    st.markdown("---")
    st.subheader("📥 Download Your Article")
    st.download_button(
        label="Download as Markdown (.md)",
        data=st.session_state.generated_article,
        file_name="medium_article.md",
        mime="text/markdown"
    )
