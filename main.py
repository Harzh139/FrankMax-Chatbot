
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional
import os
from .graph import RAGAgent

app = FastAPI(title="Justin Travels RAG Chatbot API")

# CORS middleware for frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify your frontend URL
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Request/Response models
class Message(BaseModel):
    role: str
    content: str

class ChatRequest(BaseModel):
    question: str
    chat_history: Optional[List[Message]] = []

class Source(BaseModel):
    url: str
    title: str
    content: str

class ChatResponse(BaseModel):
    answer: str
    sources: List[Source]

# Initialize RAG Agent
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
if not GROQ_API_KEY:
    raise ValueError("GROQ_API_KEY environment variable not set")

try:
    rag_agent = RAGAgent(groq_api_key=GROQ_API_KEY)
    print("RAG Agent initialized successfully!")
except Exception as e:
    print(f"Error initializing RAG Agent: {e}")
    rag_agent = None

@app.get("/")
async def root():
    """Health check endpoint"""
    return {
        "status": "online",
        "message": "Justin Travels RAG Chatbot API",
        "version": "1.0.0"
    }

@app.get("/health")
async def health_check():
    """Detailed health check"""
    return {
        "status": "healthy" if rag_agent else "unhealthy",
        "rag_agent": "initialized" if rag_agent else "not initialized",
        "vectorstore": "loaded" if rag_agent and rag_agent.vector_store.vectorstore else "not loaded"
    }

@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """Chat endpoint for RAG queries"""
    if not rag_agent:
        raise HTTPException(
            status_code=503,
            detail="RAG Agent not initialized. Please check vectorstore setup."
        )
    
    try:
        # Convert chat history to dict format
        chat_history = [
            {"role": msg.role, "content": msg.content}
            for msg in request.chat_history
        ]
        
        # Query the RAG agent
        result = rag_agent.query(
            question=request.question,
            chat_history=chat_history
        )
        
        return ChatResponse(
            answer=result["answer"],
            sources=[Source(**source) for source in result["sources"]]
        )
    
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error processing chat request: {str(e)}"
        )

@app.post("/rebuild-vectorstore")
async def rebuild_vectorstore():
    """Rebuild vectorstore from documents (for admin use)"""
    try:
        from .vectorstore import VectorStore
        
        vs = VectorStore()
        documents = vs.load_documents('documents.json')
        vs.create_vectorstore(documents)
        vs.save_vectorstore('vectorstore')
        
        # Reload in the agent
        global rag_agent
        rag_agent.vector_store.load_vectorstore('vectorstore')
        
        return {
            "status": "success",
            "message": "Vectorstore rebuilt successfully"
        }
    
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error rebuilding vectorstore: {str(e)}"
        )

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)