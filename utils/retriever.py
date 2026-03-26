import logging
import networkx as nx
import time
from typing import List, Tuple, Dict, Any
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.documents import Document
import config

# Setup logger for this module
logger = logging.getLogger("retriever")

class HybridRetriever:
    """
    Combines Vector Search with Knowledge Graph extraction for structured context retrieval.
    """
    
    def __init__(self):
        # Initialize LLM for triple extraction
        self.llm = ChatGoogleGenerativeAI(
            model=config.LLM_MODEL,
            google_api_key=config.GOOGLE_API_KEY,
            temperature=0
        )
        # In-memory knowledge graph
        self.graph = nx.Graph()
        
    def _extract_triples(self, text: str) -> List[Tuple[str, str, str]]:
        """
        Uses an LLM to extract (subject, relation, object) triples from text.
        
        Args:
            text (str): Input text chunk.
            
        Returns:
            List[Tuple[str, str, str]]: Extracted triples.
        """
        try:
            # System prompt for extraction - strictly formatted
            extraction_prompt = ChatPromptTemplate.from_template(
                "Extract knowledge triples (subject, relation, object) from the following text. "
                "Format each triple as 'S | R | O' on a new line. Only extract clear facts. "
                "Text: {text}"
            )
            
            chain = extraction_prompt | self.llm | StrOutputParser()
            output = chain.invoke({"text": text})
            
            # Parse output lines
            triples = []
            for line in output.strip().split("\n"):
                if "|" in line:
                    parts = [p.strip() for p in line.split("|")]
                    if len(parts) == 3:
                        triples.append(tuple(parts))
            
            return triples
            
        except Exception as e:
            logger.error(f"Extraction error: {e}")
            return []

    def build_graph(self, chunks: List[Document]):
        """
        Builds the NetworkX graph from a list of document chunks.
        
        Args:
            chunks (List[Document]): Chunks to process.
        """
        logger.info(f"Building graph from {len(chunks)} chunks...")
        for i, chunk in enumerate(chunks):
            # Process a subset or sampling for speed if needed, 
            # but for small student projects, processing all is fine.
            triples = self._extract_triples(chunk.page_content)
            for s, r, o in triples:
                # Add nodes and edges with relationship attribute
                self.graph.add_edge(s, o, relation=r)
            
            # Rate limiting for free tier
            time.sleep(2)
            
            if i % 5 == 0:
                logger.info(f"Processed {i+1}/{len(chunks)} chunks for KG.")
        
        logger.info(f"Graph built with {self.graph.number_of_nodes()} nodes and {self.graph.number_of_edges()} edges.")

    def get_kg_context(self, query: str) -> str:
        """
        Searches the graph for entities relevant to the query and returns their relationships.
        
        Args:
            query (str): The user query.
            
        Returns:
            str: Context extracted from the Knowledge Graph.
        """
        try:
            # Simple keyword matching for entities (in a real system, use NER)
            relevant_entities = [node for node in self.graph.nodes() if node.lower() in query.lower()]
            
            context_bullets = []
            for entity in relevant_entities:
                # Get neighbors and their relationships
                neighbors = list(self.graph.neighbors(entity))
                for neighbor in neighbors[:5]: # Limit context per entity
                    rel = self.graph[entity][neighbor].get('relation', 'is related to')
                    context_bullets.append(f"- {entity} -> {rel} -> {neighbor}")
            
            if not context_bullets:
                return "No specific relationships found in Knowledge Graph."
                
            return "\n".join(context_bullets)
            
        except Exception as e:
            logger.error(f"KG Context retrieval error: {e}")
            return ""

def get_hybrid_context(query: str, vectorstore: Any, retriever_obj: HybridRetriever) -> Dict[str, str]:
    """
    Executes hybrid retrieval: Vector Search + KG Context.
    
    Args:
        query (str): User question.
        vectorstore (Any): FAISS vector store.
        retriever_obj (HybridRetriever): Knowledge Graph object.
        
    Returns:
        Dict[str, str]: Combined context results.
    """
    # 1. Vector Retrieval
    vector_docs = vectorstore.similarity_search(query, k=3)
    vector_context = "\n\n".join([doc.page_content for doc in vector_docs])
    
    # 2. KG Retrieval
    kg_context = retriever_obj.get_kg_context(query)
    
    return {
        "vector": vector_context,
        "kg": kg_context,
        "combined": f"KNOWLEDGE GRAPH CONTEXT:\n{kg_context}\n\nDOCUMENT CONTEXT:\n{vector_context}"
    }
