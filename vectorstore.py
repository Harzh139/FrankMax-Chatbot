
import json
import os
import pickle
from typing import List, Dict
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

class VectorStore:
    def __init__(self, embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"):
        """Initialize vector store with semantic embeddings"""
        print("Initializing semantic search with sentence transformers...")
        self.embeddings = HuggingFaceEmbeddings(
            model_name=embedding_model,
            model_kwargs={'device': 'cpu'},
            encode_kwargs={'normalize_embeddings': True}  # Normalize for cosine similarity
        )
        self.vectorstore = None
        # Semantic-aware text splitter
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=800,  # Optimal for semantic coherence
            chunk_overlap=150,  # Higher overlap for context preservation
            length_function=len,
            separators=["\n\n", "\n", ". ", "! ", "? ", "; ", ", ", " ", ""],  # Semantic boundaries
            is_separator_regex=False
        )
    
    def load_documents(self, file_path):
        import json
        import os

        full_path = os.path.join(os.path.dirname(__file__), file_path)

        with open(full_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        documents = []

        for item in data:
            # Check if it's the new format (content + metadata)
            if "content" in item and "metadata" in item:
                documents.append(
                    Document(
                        page_content=item["content"],
                        metadata=item["metadata"]
                    )
                )
            # Fallback for old format (crawler output)
            else:
                # Combine all text fields
                text_parts = []

                if "title" in item and item["title"]:
                    text_parts.append(item["title"])

                if "headings" in item:
                    text_parts.extend([h["text"] for h in item["headings"]])

                if "paragraphs" in item:
                    text_parts.extend(item["paragraphs"])

                if "meta_description" in item and item["meta_description"]:
                    text_parts.append(item["meta_description"])

                combined_text = "\n".join(text_parts)

                documents.append(
                    Document(
                        page_content=combined_text,
                        metadata={"source": item.get("url", "unknown")}
                    )
                )

        return documents

    
    def create_vectorstore(self, documents: List[Document]) -> FAISS:
        """Create FAISS vectorstore with semantic embeddings"""
        print("Splitting documents into semantically coherent chunks...")
        chunks = self.text_splitter.split_documents(documents)
        print(f"Created {len(chunks)} semantic chunks")
        
        print("Creating semantic embeddings (this may take a few minutes)...")
        self.vectorstore = FAISS.from_documents(chunks, self.embeddings)
        print("✓ Semantic vectorstore created successfully!")
        
        return self.vectorstore
    
    def save_vectorstore(self, path: str = 'vectorstore'):
        """Save vectorstore to disk"""
        if self.vectorstore is None:
            raise ValueError("No vectorstore to save. Create one first.")
        
        os.makedirs(path, exist_ok=True)
        self.vectorstore.save_local(path)
        print(f"✓ Semantic vectorstore saved to {path}")
    
    def load_vectorstore(self, path: str = 'vectorstore') -> FAISS:
        """Load vectorstore from disk"""
        if not os.path.exists(path):
            raise ValueError(f"Vectorstore path {path} does not exist")
        
        self.vectorstore = FAISS.load_local(
            path, 
            self.embeddings,
            allow_dangerous_deserialization=True
        )
        print(f"✓ Semantic vectorstore loaded from {path}")
        return self.vectorstore
    
    def semantic_search(self, query: str, k: int = 4, score_threshold: float = 0.0) -> List[Document]:
        """
        Perform semantic similarity search
        Returns documents most semantically similar to the query
        """
        if self.vectorstore is None:
            raise ValueError("No vectorstore loaded. Load or create one first.")
        
        print(f"Performing semantic search for: '{query}'")
        results = self.vectorstore.similarity_search(query, k=k)
        print(f"Found {len(results)} semantically relevant documents")
        return results
    
    def semantic_search_with_score(self, query: str, k: int = 4) -> List[tuple]:
        """
        Semantic search with relevance scores (0-1, higher is more similar)
        Uses cosine similarity for semantic matching
        """
        if self.vectorstore is None:
            raise ValueError("No vectorstore loaded. Load or create one first.")
        
        print(f"Performing semantic search with scores for: '{query}'")
        results = self.vectorstore.similarity_search_with_score(query, k=k)
        
        # Display relevance scores
        for i, (doc, score) in enumerate(results, 1):
            # FAISS returns distance, convert to similarity (lower distance = higher similarity)
            similarity = 1 / (1 + score)
            print(f"  Result {i}: Semantic similarity = {similarity:.3f}")
        
        return results
    
    def mmr_search(self, query: str, k: int = 4, fetch_k: int = 20, lambda_mult: float = 0.5) -> List[Document]:
        """
        Maximum Marginal Relevance (MMR) search for semantic diversity
        - Balances relevance and diversity
        - fetch_k: number of docs to fetch before MMR
        - lambda_mult: 0 = max diversity, 1 = max relevance
        """
        if self.vectorstore is None:
            raise ValueError("No vectorstore loaded. Load or create one first.")
        
        print(f"Performing MMR semantic search (diversity-aware)")
        results = self.vectorstore.max_marginal_relevance_search(
            query, 
            k=k, 
            fetch_k=fetch_k,
            lambda_mult=lambda_mult
        )
        print(f"Found {len(results)} diverse, semantically relevant documents")
        return results
    
    def get_semantic_retriever(self, k: int = 4, search_type: str = "similarity"):
        """
        Get retriever interface for LangChain with semantic search
        search_type options:
        - "similarity": Standard semantic similarity
        - "mmr": Maximum marginal relevance (diversity)
        - "similarity_score_threshold": Only docs above threshold
        """
        if self.vectorstore is None:
            raise ValueError("No vectorstore loaded. Load or create one first.")
        
        if search_type == "mmr":
            return self.vectorstore.as_retriever(
                search_type="mmr",
                search_kwargs={
                    "k": k,
                    "fetch_k": 20,
                    "lambda_mult": 0.5
                }
            )
        elif search_type == "similarity_score_threshold":
            return self.vectorstore.as_retriever(
                search_type="similarity_score_threshold",
                search_kwargs={
                    "score_threshold": 0.5,
                    "k": k
                }
            )
        else:
            return self.vectorstore.as_retriever(
                search_type="similarity",
                search_kwargs={"k": k}
            )


# Usage
if __name__ == "__main__":
    # Initialize vector store with semantic search
    print("="*60)
    print("SEMANTIC SEARCH VECTORSTORE")
    print("="*60)
    vs = VectorStore()
    
    # Load documents
    documents = vs.load_documents('scraped_data.json')
    
    # Create semantic vectorstore
    vs.create_vectorstore(documents)
    
    # Save vectorstore
    vs.save_vectorstore('vectorstore')
    
    # Test semantic search
    print("\n" + "="*60)
    print("TESTING SEMANTIC SEARCH")
    print("="*60)
    
    test_queries = [
        "What travel packages are available?",
        "How do I book a tour?",
        "Contact information"
    ]
    
    for query in test_queries:
        print(f"\n📍 Query: {query}")
        print("-" * 60)
        
        # Standard semantic search
        results = vs.semantic_search(query, k=3)
        
        for i, doc in enumerate(results, 1):
            print(f"\n  Result {i}:")
            print(f"  Content: {doc.page_content[:150]}...")
            print(f"  Source: {doc.metadata.get('url', 'N/A')}")
        
        # Semantic search with scores
        print(f"\n  🔍 Semantic Relevance Scores:")
        scored_results = vs.semantic_search_with_score(query, k=3)
        
        print("\n" + "="*60)
    
    print("\n✓ Semantic search vectorstore ready!")