import logging
from typing import List, Optional
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_core.documents import Document
import config

# Setup logger for this module
logger = logging.getLogger("document_loader")

def load_document(file_path: str) -> List[Document]:
    """
    Loads documents from different file formats (PDF, TXT).
    
    Args:
        file_path (str): The absolute path to the file to be loaded.
        
    Returns:
        List[Document]: List of LangChain Document objects containing content and metadata.
        
    Example:
        >>> docs = load_document("C:/data/project.pdf")
        >>> print(len(docs))
        15
    """
    try:
        # Determine loader based on file extension
        if file_path.lower().endswith('.pdf'):
            logger.info(f"Loading PDF file: {file_path}")
            loader = PyPDFLoader(file_path)
        elif file_path.lower().endswith('.txt'):
            logger.info(f"Loading TXT file: {file_path}")
            loader = TextLoader(file_path)
        else:
            raise ValueError(f"Unsupported file format: {file_path}")
            
        # Extract documents
        docs = loader.load()
        logger.info(f"Successfully loaded {len(docs)} document objects.")
        return docs
        
    except FileNotFoundError:
        logger.error(f"File not found: {file_path}")
        return []
    except Exception as e:
        logger.error(f"Error loading document {file_path}: {e}")
        return []
