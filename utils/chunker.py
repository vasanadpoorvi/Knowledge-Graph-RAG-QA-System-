import logging
from typing import List
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
import config

# Setup logger for this module
logger = logging.getLogger("chunker")

def split_text(documents: List[Document]) -> List[Document]:
    """
    Splits long documents into smaller chunks for better retrieval and LLM context management.
    
    Args:
        documents (List[Document]): List of documents to split.
        
    Returns:
        List[Document]: List of chunked documents.
        
    Example:
        >>> docs = load_document("data.txt")
        >>> chunks = split_text(docs)
        >>> print(len(chunks))
        45
    """
    try:
        # Configuration from config.py
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=config.CHUNK_SIZE,
            chunk_overlap=config.CHUNK_OVERLAP,
            separators=["\n\n", "\n", " ", ""]
        )
        
        # Split documents into chunks
        chunks = text_splitter.split_documents(documents)
        logger.info(f"Successfully split {len(documents)} docs into {len(chunks)} chunks.")
        return chunks
        
    except Exception as e:
        logger.error(f"Error splitting text: {e}")
        return []
