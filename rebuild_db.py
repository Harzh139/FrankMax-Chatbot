import sys
import os

# Add app directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), "app"))

from vectorstore import VectorStore

def rebuild():
    print("Rebuilding vector store...")
    vs = VectorStore()
    
    # Path to documents.json
    docs_path = os.path.join(os.path.dirname(__file__), "app", "documents.json")
    
    if not os.path.exists(docs_path):
        print(f"Error: {docs_path} not found!")
        return
        
    documents = vs.load_documents("documents.json")
    print(f"Loaded {len(documents)} documents.")
    
    vs.create_vectorstore(documents)
    
    # Save to app/vectorstore
    save_path = os.path.join(os.path.dirname(__file__), "app", "vectorstore")
    vs.save_vectorstore(save_path)
    print("Vector store rebuilt successfully!")

if __name__ == "__main__":
    rebuild()
