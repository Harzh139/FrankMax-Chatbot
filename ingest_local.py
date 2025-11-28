import os
import glob
import json
import re
from typing import List, Dict
from bs4 import BeautifulSoup

# Path to the Next.js app pages
FRONTEND_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../Justin-TravelTourism-website/app"))
OUTPUT_FILE = os.path.join(os.path.dirname(__file__), "documents.json")

def clean_text(text: str) -> str:
    """Clean and normalize text"""
    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text)
    return text.strip()

def extract_text_from_tsx(file_path: str) -> str:
    """Extract meaningful text from a TSX file"""
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()
        
        # Simple heuristic: treat TSX/JSX like HTML and use BeautifulSoup
        # It won't be perfect but should get the visible text
        soup = BeautifulSoup(content, 'html.parser')
        
        # Remove script and style elements
        for script in soup(["script", "style"]):
            script.decompose()
            
        text = soup.get_text(separator=' ')
        
        # Clean up the text
        lines = (line.strip() for line in text.splitlines())
        chunks = (phrase.strip() for line in lines for phrase in line.split("  "))
        text = '\n'.join(chunk for chunk in chunks if chunk)
        
        # Remove import statements and common code artifacts that might leak through
        text = re.sub(r'import .*?;', '', text)
        text = re.sub(r'export default .*?', '', text)
        text = re.sub(r'const .*? =', '', text)
        
        return text
    except Exception as e:
        print(f"Error reading {file_path}: {e}")
        return ""

def ingest_local_files() -> List[Dict]:
    """Ingest local TSX files and format for vector store"""
    documents = []
    
    # Find all page.tsx files
    search_pattern = os.path.join(FRONTEND_DIR, "**", "page.tsx")
    files = glob.glob(search_pattern, recursive=True)
    
    print(f"Found {len(files)} pages to ingest.")
    
    for file_path in files:
        print(f"Processing: {file_path}")
        
        # Determine a relative URL or title based on the file path
        rel_path = os.path.relpath(file_path, FRONTEND_DIR)
        # e.g., "page.tsx" -> "/"
        # e.g., "places\page.tsx" -> "/places"
        
        if rel_path == "page.tsx":
            url_path = "/"
            title = "Home Page"
        else:
            # Remove \page.tsx and convert \ to /
            dir_path = os.path.dirname(rel_path).replace("\\", "/")
            url_path = f"/{dir_path}"
            title = f"{dir_path.capitalize()} Page"
            
        content = extract_text_from_tsx(file_path)
        
        if content and len(content) > 50: # Filter out empty or too short files
            documents.append({
                "content": content,
                "metadata": {
                    "url": url_path,
                    "title": title,
                    "source": "Local File System"
                }
            })
            
    return documents

if __name__ == "__main__":
    print("Starting local ingestion...")
    docs = ingest_local_files()
    
    with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
        json.dump(docs, f, indent=2, ensure_ascii=False)
        
    print(f"Successfully created {len(docs)} documents in {OUTPUT_FILE}")
