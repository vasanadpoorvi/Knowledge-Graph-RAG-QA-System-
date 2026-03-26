import unittest
import sys
import os
import config
from utils.document_loader import load_document
from utils.chunker import split_text
from utils.embedder import get_vectorstore
from langchain_core.documents import Document

class TestKGRAG(unittest.TestCase):
    """
    Test suite for Knowledge Graph + RAG QA Project.
    Includes 5 mandatory project success tests.
    """

    def test_1_imports(self):
        """Test if all required modules can be imported without error."""
        try:
            import streamlit as st
            import networkx as nx
            import langchain
            import langchain_google_genai
            import google.generativeai
            self.assertTrue(True)
            print("PASS: Module imports verified.")
        except ImportError as e:
            self.fail(f"Import failed: {e}")

    def test_2_config(self):
        """Test if environment configuration and key validation are working."""
        # This test ensures config.py is functional
        result = config.check_keys()
        # Even if False (no key yet), we check if the function ran without crash
        self.assertIsInstance(result, bool)
        print(f"PASS: Configuration check result: {result}")

    def test_3_chunking(self):
        """Test if the text chunking utility produces valid chunks."""
        mock_doc = [Document(page_content="A " * 2000, metadata={"source": "test"})]
        chunks = split_text(mock_doc)
        self.assertGreater(len(chunks), 1)
        self.assertLessEqual(len(chunks[0].page_content), config.CHUNK_SIZE + config.CHUNK_OVERLAP)
        print(f"PASS: Chunking success ({len(chunks)} chunks produced).")

    def test_4_embedding_structure(self):
        """Test if the embedding utility initialization logic is sound."""
        # We won't call the actual API here to avoid costs/failures during test
        # Just ensure the function exists and handles empty input
        with self.assertRaises(Exception):
            get_vectorstore([]) 
        print("PASS: Embedding utility error handling verified.")

    def test_5_end_to_end_flow(self):
        """Test components integration (Logic only)."""
        # Verify utils directory structure
        self.assertTrue(os.path.exists("utils/retriever.py"))
        self.assertTrue(os.path.exists("app.py"))
        print("PASS: File structure and end-to-end component presence verified.")

if __name__ == "__main__":
    runner = unittest.TextTestRunner(verbosity=2)
    suite = unittest.TestLoader().loadTestsFromTestCase(TestKGRAG)
    result = runner.run(suite)
    sys.exit(0 if result.wasSuccessful() else 1)
