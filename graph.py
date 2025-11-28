
from typing import TypedDict, List, Annotated
from langgraph.graph import StateGraph, END
from langchain_groq import ChatGroq
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, AIMessage
from .vectorstore import VectorStore
import os
from dotenv import load_dotenv
from groq import Groq

# Load environment variables
load_dotenv()



#client = Groq(api_key=os.getenv(GROQ_API_KEY))
# Define the state
class GraphState(TypedDict):
    question: str
    context: List[Document]
    answer: str
    chat_history: List[dict]

class RAGAgent:
    def __init__(self, groq_api_key: str):
        """Initialize RAG Agent with Groq LLM"""
        self.llm = ChatGroq(
            groq_api_key = os.getenv("GROQ_API_KEY"),
            model_name="llama-3.3-70b-versatile",
            temperature=0.3
        )
        
        # Initialize vector store
        self.vector_store = VectorStore()
        try:
            self.vector_store.load_vectorstore('app/vectorstore')
            print("Vectorstore loaded successfully!")
        except Exception as e:
            print(f"Error loading vectorstore: {e}")
            print("Please run vectorstore.py first to create the vectorstore.")
            raise
        
        # Build the graph
        self.graph = self._build_graph()
    
    def retrieve_context(self, state: GraphState) -> GraphState:
        """Retrieve semantically relevant context from vector store"""
        question = state["question"]
        print(f"🔍 Performing semantic search for: {question}")
        
        # Use semantic search with MMR for diversity
        context = self.vector_store.mmr_search(question, k=4, fetch_k=20, lambda_mult=0.5)
        
        state["context"] = context
        print(f"✓ Retrieved {len(context)} semantically relevant documents")
        return state
    
    def generate_answer(self, state: GraphState) -> GraphState:
        """Generate answer using LLM with context"""
        question = state["question"]
        context = state["context"]
        chat_history = state.get("chat_history", [])
        
        # Format context
        context_text = "\n\n".join([
            f"Document {i+1} (Source: {doc.metadata.get('url', 'N/A')}):\n{doc.page_content}"
            for i, doc in enumerate(context)
        ])
        
        # Format chat history
        history_text = ""
        if chat_history:
            history_text = "Previous conversation:\n"
            for msg in chat_history[-4:]:  # Last 4 messages
                role = msg.get("role", "user")
                content = msg.get("content", "")
                history_text += f"{role.capitalize()}: {content}\n"
            history_text += "\n"
        
        # Create prompt
        prompt = f"""You are a helpful assistant for Justin Travels and Tour website. Use the following context to answer the user's question accurately and helpfully.

{history_text}Context from the website:
{context_text}

User Question: {question}

Instructions:
- Answer based on the provided context
- If the context doesn't contain enough information, say so politely
- Be conversational and helpful
- Include relevant details like URLs when appropriate
- Keep responses concise but informative

Answer:"""
        
        # Generate response
        print("Generating answer...")
        response = self.llm.invoke(prompt)
        
        state["answer"] = response.content
        return state
    
    def _build_graph(self) -> StateGraph:
        """Build the LangGraph workflow"""
        workflow = StateGraph(GraphState)
        
        # Add nodes
        workflow.add_node("retrieve", self.retrieve_context)
        workflow.add_node("generate", self.generate_answer)
        
        # Add edges
        workflow.set_entry_point("retrieve")
        workflow.add_edge("retrieve", "generate")
        workflow.add_edge("generate", END)
        
        # Compile graph
        return workflow.compile()
    
    def query(self, question: str, chat_history: List[dict] = None) -> dict:
        """Query the RAG system"""
        initial_state = {
            "question": question,
            "context": [],
            "answer": "",
            "chat_history": chat_history or []
        }
        
        # Run the graph
        result = self.graph.invoke(initial_state)
        
        return {
            "answer": result["answer"],
            "sources": [
                {
                    "url": doc.metadata.get("url", "N/A"),
                    "title": doc.metadata.get("title", "N/A"),
                    "content": doc.page_content[:200] + "..."
                }
                for doc in result["context"]
            ]
        }


# Usage example
if __name__ == "__main__":
    # Set your Groq API key
    GROQ_API_KEY = os.getenv("GROQ_API_KEY", "your-api-key-here")
    
    # Initialize agent
    agent = RAGAgent(groq_api_key=GROQ_API_KEY)
    
    # Test queries
    test_questions = [
        "What services does Justin Travels offer?",
        "How can I contact Justin Travels?",
        "What are the tour packages available?"
    ]
    
    print("\n" + "="*50)
    print("Testing RAG Agent")
    print("="*50)
    
    chat_history = []
    
    for question in test_questions:
        print(f"\nQuestion: {question}")
        print("-" * 50)
        
        result = agent.query(question, chat_history)
        
        print(f"Answer: {result['answer']}")
        print(f"\nSources used: {len(result['sources'])}")
        for i, source in enumerate(result['sources'], 1):
            print(f"  {i}. {source['title']} - {source['url']}")
        
        # Update chat history
        chat_history.append({"role": "user", "content": question})
        chat_history.append({"role": "assistant", "content": result['answer']})
        
        print("="*50)