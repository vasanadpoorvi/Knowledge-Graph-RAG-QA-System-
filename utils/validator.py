import logging
from typing import Tuple
import config

# Setup logger for this module
logger = logging.getLogger("validator")

def validate_query(query: str) -> Tuple[bool, str]:
    """
    Validates the user query for safety, length, and content.
    
    Args:
        query (str): The raw user query.
        
    Returns:
        Tuple[bool, str]: (Is Valid, Error Message/Cleaned Query)
        
    Example:
        >>> ok, res = validate_query("What is AI?")
        >>> if ok: print(res)
    """
    try:
        if not query or len(query.strip()) < 3:
            return False, "Query is too short. Please ask a more specific question."
            
        if len(query) > 500:
            return False, "Query is too long. Please shorten your question (max 500 chars)."
            
        # Basic injection/safety check (can be expanded)
        blacklist = ["drop table", "truncate", "delete from", "api_key"]
        for word in blacklist:
            if word in query.lower():
                logger.warning(f"Blocked suspicious query: {query}")
                return False, "Your query contains restricted keywords. Please rephrase."
                
        return True, query.strip()
        
    except Exception as e:
        logger.error(f"Validation error: {e}")
        return False, "An error occurred during query validation."
