import logging
import os
from typing import List
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
import config

# Setup logger for this module
logger = logging.getLogger("embedder")

def get_vectorstore(chunks: List[Document]) -> FAISS:
    """
    Creates a FAISS vector store from text chunks using Google Generative AI embeddings.
    
    Args:
        chunks (List[Document]): List of chunked documents.
        
    Returns:
        FAISS: initialized vector store database.
        
    Example:
        >>> chunks = split_text(docs)
        >>> vstore = get_vectorstore(chunks)
        >>> print(vstore.similarity_search("Who?"))
        [Document(page_content="...")]
    """
    try:
        # Configuration check
        if not config.GOOGLE_API_KEY:
            raise ValueError("GOOGLE_API_KEY not found in configuration.")
            
        # Initialize embeddings
        embeddings = GoogleGenerativeAIEmbeddings(
            google_api_key=config.GOOGLE_API_KEY,
            model=config.EMBEDDING_MODEL
        )
        
        # Create vector store
        logger.info(f"Generating embeddings for {len(chunks)} chunks...")
        vectorstore = FAISS.from_documents(chunks, embeddings)
        
        # Optionally save to disk (commented out for in-memory use in Streamlit)
        # vectorstore.save_local("faiss_index")
        
        logger.info("Successfully created vector store.")
        return vectorstore
        
    except Exception as e:
        logger.error(f"Error creating vector store: {e}")
        # Return empty store or handle gracefully
        raise
