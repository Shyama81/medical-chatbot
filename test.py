import os
from langchain_community.document_loaders import PyPDFLoader, DirectoryLoader, TextLoader, CSVLoader, JSONLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
import chromadb

# Define paths
DATA_PATH = "data/"
CHROMA_DB_PATH = "vectorstore/chroma_db"
# Giving name to our collection
COLLECTION_NAME = "medical_chatbot_kb"
CHROMA_HOST = "192.168.3.105"
CHROMA_PORT = "8000"


# 1. Choose the Multilingual Embedding Model
def get_embedding_model():
    """Loads the multilingual embedding model."""
    # This model understands both English and Nepali (and many other languages)
    model_name = "sentence-transformers/paraphrase-multilingual-mpnet-base-v2"
    # embedding_model = HuggingFaceEmbeddings(model_name='intfloat/multilingual-e5-large')
    print(f"Loading multilingual embedding model: {model_name}...")
    embedding_model = HuggingFaceEmbeddings(model_name=model_name)
    print("Embedding model loaded.")
    return embedding_model


def load_all_documents(directory_path):
    # Load PDF files
    print("Loading PDF documents...")
    pdf_loader = DirectoryLoader(directory_path, glob="**/*.pdf", loader_cls=PyPDFLoader, show_progress=True)
    pdf_documents = pdf_loader.load()
    print(f"Loaded {len(pdf_documents)} pages from PDF files.")

    # Load text files
    # print("Loading text documents...")
    # text_loader = DirectoryLoader(directory_path, glob="**/*.txt", loader_cls=TextLoader, show_progress=True)
    # text_documents = text_loader.load()
    # print(f"Loaded {len(text_documents)} text files.")

    #  Load CSV files
    # print("Loading CSV documents...")
    # The CSVLoader will treat each row as a separate document.
    # csv_loader = DirectoryLoader(directory_path, glob="**/*.csv", loader_cls=CSVLoader, show_progress=True,
    #                            loader_kwargs={'encoding': 'utf-8'})
    # csv_documents = csv_loader.load()
    # print(f"Loaded {len(csv_documents)} rows from CSV files.")

    json_documents = []
    for filename in os.listdir(directory_path):
        if filename.endswith(".json"):
            file_path = os.path.join(directory_path, filename)
            print(f"Loading JSON file: {file_path}")
            jq_schema = None
            if 'faq' in filename.lower():
                print(f"Applying FAQ schema to {filename}")
                jq_schema = '(.en[], .ne[])|{page_content: .a, "question": .q}'
            elif 'doctors' in filename.lower():
                print(f"Applying Doctor schema  to {filename}")
                jq_schema = """ .[] | {
                    page_content: (
                    "Dr. " + .name +
                    " (slug: " + .slug + ")" +
                    " is a specialist in " + (.specialty | map(.en) | join(", ")) +
                    ". Available on: " + (.schedule | keys_unsorted | join(", "))
                  ),
                  metadata: {
                    source: "doctors.json",
                    slug: .slug,
                    name: .name
                  }
                }"""
        if jq_schema:
            loader = JSONLoader(
                file_path=file_path,
                jq_schema=jq_schema,
                text_content=True
            )
        try:

            json_documents.extend(loader.load())
        except Exception as e:
            print(f"Error loading {filename}: {e}")
    print(f"Loaded {len(json_documents)} records from JSON files.")
    # Combine all the document lists
    all_documents = pdf_documents + json_documents
    print(f"Total documents to process: {len(all_documents)}")

    return all_documents


def split_documents(documents):
    """Splits documents into smaller chunks."""
    print("Splitting documents into chunks...")
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    texts = text_splitter.split_documents(documents)
    print(f"Created {len(texts)} text chunks.")
    return texts


def generate_document_ids(chunks):
    """Generate unique ID for each document chunk based on its content and metadata."""
    ids = []
    for chunk in chunks:
        # create a unique string from source and content
        unique_string = f"{chunk.metadata.get('source', '')}-{chunk.page_content}"
        # Create a SHA256 hash as the ID
        doc_id = hashlib.sha256(unique_string.encode()).hexdigest()
        ids.append(doc_id)  # Add hash to ids list.
    return ids


if __name__ == '__main__':
    # Load all documents from the source directory
    documents = load_all_documents(DATA_PATH)
    chunks = split_documents(documents)
    # generate unique IDS for each chunks
    new_chunk_ids = generate_document_ids(chunks)
    # connect to server
    client = chromadb.HttpClient(host=CHROMA_HOST, port=CHROMA_PORT)
    collection = client.get_or_create_collection(  # doesnot create or fail or create duplicate
        name=COLLECTION_NAME)
    existing_ids = set(collection.get(include=[])['ids'])
    print(f"Found {len(existing_ids)} existing documents in the database.")

    new_chunks_to_add = []
    new_ids_to_add = []
    for i, chunk_id in enumerate(new_chunk_ids):
        if chunk_id not in existing_ids:
            new_chunks_to_add.append(chunks[i])
            new_ids_to_add.append(chunk_id)

    if new_chunks_to_add:
        print(f"Adding {len(new_chunks_to_add)} new documents...")
        embedding_model = get_embedding_model()

        vector_store = Chroma(client=client, collection_name=COLLECTION_NAME, embedding_function=embedding_model)
        vector_store.add_documents(documents=new_chunks_to_add, ids=new_ids_to_add)
        print("knowledge base update complete")
else:
    print("knowledge base already up-to-date")
