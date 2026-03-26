import streamlit as st
import os
import tempfile
import logging
import config
from utils import load_document, split_text, get_vectorstore, get_hybrid_context, validate_query
from utils.retriever import HybridRetriever
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, SystemMessage

# Configure Logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("app")

# Configure Page
st.set_page_config(
    page_title="KG + RAG QA System",
    page_icon="🧠",
    layout="wide"
)

# Custom CSS for Premium Look
st.markdown("""
    <style>
    .main { background-color: #f8f9fa; }
    .stButton>button { width: 100%; border-radius: 5px; height: 35px; background-color: #007bff; color: white; }
    .chat-bubble { padding: 10px; border-radius: 10px; margin-bottom: 10px; }
    .user-bubble { background-color: #e9ecef; }
    .ai-bubble { background-color: #d1ecf1; border-left: 5px solid #007bff; }
    </style>
""", unsafe_allow_html=True)

# Application Logo/Header
st.title("🧠 Knowledge Graph + RAG QA System")
st.markdown("---")

# Sidebar for Setup
with st.sidebar:
    st.header("⚙️ System Setup")
    
    # API Key Status
    if config.check_keys():
        st.success("API Keys Validated ✅")
    else:
        st.error("Missing/Invalid API Keys ❌")
        st.info("Check your .env file")
        
    # File Uploader
    uploaded_file = st.file_uploader("Upload Data (PDF/TXT)", type=["pdf", "txt"])
    
    # Process Button
    if st.button("Build Knowledge Base"):
        if not uploaded_file:
            st.error("Please upload a file first!")
        elif not config.check_keys():
            st.error("API Keys not configured!")
        else:
            with st.spinner("Processing documents..."):
                try:
                    # 1. Save uploaded file temporarily
                    with tempfile.NamedTemporaryFile(delete=False, suffix=f".{uploaded_file.name.split('.')[-1]}") as tmp:
                        tmp.write(uploaded_file.getvalue())
                        tmp_path = tmp.name
                    
                    # 2. Load and Chunk
                    docs = load_document(tmp_path)
                    chunks = split_text(docs)
                    st.session_state.chunks = chunks
                    
                    # 3. Embed (FAISS)
                    st.info("Generating Vector Embeddings...")
                    vectorstore = get_vectorstore(chunks)
                    st.session_state.vectorstore = vectorstore
                    
                    # 4. Build Knowledge Graph
                    st.info("Extracting Knowledge Graph Triples...")
                    retriever = HybridRetriever()
                    retriever.build_graph(chunks)
                    st.session_state.retriever = retriever
                    
                    st.success(f"System Ready! (Nodes: {retriever.graph.number_of_nodes()})")
                    os.unlink(tmp_path) # Cleanup
                    
                except Exception as e:
                    st.error(f"Processing Error: {str(e)}")

# Initialize Chat History
if "messages" not in st.session_state:
    st.session_state.messages = []

# Main UI Logic
if "vectorstore" not in st.session_state:
    st.warning("👈 Please upload and process a file to begin.")
else:
    # Query Input
    query = st.text_input("Ask a question about the documents:")
    
    if st.button("Run QA"):
        is_valid, msg = validate_query(query)
        if not is_valid:
            st.error(msg)
        else:
            with st.spinner("Retrieving hybrid context..."):
                try:
                    # 1. Hybrid Retrieval
                    context = get_hybrid_context(
                        query, 
                        st.session_state.vectorstore, 
                        st.session_state.retriever
                    )
                    
                    # 2. Augment Prompt & Generate Answer
                    llm = ChatGoogleGenerativeAI(model=config.LLM_MODEL, google_api_key=config.GOOGLE_API_KEY)
                    
                    system_prompt = (
                        "You are a helpful assistant. Use the following Knowledge Graph "
                        "and Document context to answer the user query. If you don't know, say so. "
                        "Cite specific relations or text if possible.\n\n"
                        f"{context['combined']}"
                    )
                    
                    messages = [
                        SystemMessage(content=system_prompt),
                        HumanMessage(content=query)
                    ]
                    
                    response = llm.invoke(messages)
                    
                    # 3. Display Results
                    st.markdown("### Answer")
                    # Handle multi-part/block format if returned as a list
                    if isinstance(response.content, list):
                        # Extract the 'text' field from the first block if it exists
                        ans_text = ""
                        for part in response.content:
                            if isinstance(part, dict) and "text" in part:
                                ans_text += part["text"]
                            else:
                                ans_text += str(part)
                    else:
                        ans_text = response.content
                    
                    st.write(ans_text)
                    
                    # Download button for response
                    st.download_button(
                        label="Download Answer",
                        data=str(ans_text),
                        file_name="qa_result.txt",
                        mime="text/plain"
                    )
                    
                    # Expander for Citations
                    with st.expander("🔍 View Hybrid Citations"):
                        st.subheader("Knowledge Graph Context")
                        st.text(str(context.get('kg', '')))
                        st.subheader("Vector Context (Top Chunks)")
                        st.text(str(context.get('vector', '')))
                        
                except Exception as e:
                    logger.error(f"App Runtime Error: {e}", exc_info=True)
                    st.error(f"Retriever Error: {str(e)}")

# Footer
st.markdown("---")
st.caption(f"Project Build v{config.VERSION} | College Project Framework")
