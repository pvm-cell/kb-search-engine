import os
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.vectorstores import Chroma

DATA_PATH = "data"            # Folder containing ai_intro.pdf
DB_PATH = "chroma_db"         # Folder to store Chroma collection
COLLECTION_NAME = "knowledge_base"

# Load PDF
docs = []
pdf_file = os.path.join(DATA_PATH, "ai_intro.pdf")
loader = PyPDFLoader(pdf_file)
docs.extend(loader.load())

# Split into chunks
splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
chunks = splitter.split_documents(docs)

# Generate embeddings
embedding = OllamaEmbeddings(model="mxbai-embed-large")

# Create / persist Chroma collection
vectordb = Chroma.from_documents(
    documents=chunks,
    embedding=embedding,
    persist_directory=DB_PATH,
    collection_name=COLLECTION_NAME
)
vectordb.persist()

print(f"✅ Ingested {len(chunks)} chunks from ai_intro.pdf into '{COLLECTION_NAME}'")
