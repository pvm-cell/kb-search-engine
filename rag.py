import ollama
import chromadb
from chromadb.config import Settings

DB_PATH = "chroma_db"
COLLECTION_NAME = "knowledge_base"

# Connect to Chroma DB
client = chromadb.Client(Settings(persist_directory=DB_PATH))

# Use get_or_create_collection to avoid NotFoundError
col = client.get_or_create_collection(name=COLLECTION_NAME)

def query_kb(q: str):
    # Generate embedding for query
    qvec = ollama.embed(model="mxbai-embed-large", input=q)["embeddings"][0]

    # Retrieve top 3 relevant chunks
    results = col.query(query_embeddings=[qvec], n_results=3)
    snippets = results["documents"][0]

    # Build prompt
    prompt = "Use only the info below to answer:\n"
    for s in snippets:
        prompt += f"- {s}\n"
    prompt += f"\nQuestion: {q}\nAnswer briefly:"

    # Run LLM
    response = ollama.chat(model="gemma2:2b", messages=[{"role": "user", "content": prompt}])
    ans = response['message']['content']

    return ans

# Test locally
if __name__ == "__main__":
    print(query_kb("What is AI used for?"))
