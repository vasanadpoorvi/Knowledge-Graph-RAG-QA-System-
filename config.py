import os
import logging
from dotenv import load_dotenv
from typing import Optional

# Load environment variables from .env file
load_dotenv()

# Logging configuration
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger("config")

# Project Constants
PROJECT_NAME = "Knowledge Graph + RAG QA System"
VERSION = "1.0.0"

# Model Configurations
LLM_MODEL = "models/gemini-flash-latest"  # Verified stable free-tier model
EMBEDDING_MODEL = "models/gemini-embedding-001"
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 100

# File Paths
DATA_DIR = os.path.join(os.getcwd(), "data")
if not os.path.exists(DATA_DIR):
    os.makedirs(DATA_DIR)

# API Keys
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

def check_keys() -> bool:
    """
    Validates that all necessary API keys are present.
    
    Returns:
        bool: True if keys are valid, False otherwise.
        
    Example:
        >>> if check_keys():
        ...     print("Ready to go!")
    """
    try:
        if not GOOGLE_API_KEY or GOOGLE_API_KEY == "AIzaSy...":
            logger.error("GOOGLE_API_KEY is missing or invalid in .env")
            return False
            
        logger.info("API Keys validated successfully.")
        return True
    except Exception as e:
        logger.error(f"Error checking keys: {e}")
        return False

# Export check for command-line verification
if __name__ == "__main__":
    print(check_keys())
