# create_multilingual_vectorstore.py
import os
from langchain_community.document_loaders import PyPDFLoader, DirectoryLoader,  TextLoader, CSVLoader,JSONLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

# Define path
DATA_PATH = "data/"
DB_FAISS_PATH = "vectorstore/db_faiss_multilingual"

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

    # #  Load CSV files
    # print("Loading CSV documents...")
    # # The CSVLoader will treat each row as a separate document.
    # csv_loader = DirectoryLoader(directory_path, glob="**/*.csv", loader_cls=CSVLoader, show_progress=True,
    #                              loader_kwargs={'encoding': 'utf-8'})
    # csv_documents = csv_loader.load()
    # print(f"Loaded {len(csv_documents)} rows from CSV files.")
    json_documents = []
    for filename in os.listdir(directory_path):
        if filename.endswith(".json"):
            file_path = os.path.join(directory_path, filename)
            print(f"Loading JSON file: {file_path}")
            jq_schema = '(.en[], .ne[])|{page_content: .a, "question": .q}'
            loader = JSONLoader(
                file_path=file_path,
                jq_schema=jq_schema,
                text_content=False
            )
            json_documents.extend(loader.load())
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

def create_vector_store(texts, embedding_model, db_path):
    """Creates and saves a FAISS vector store."""
    print("Creating vector store... This may take a while.")
    db = FAISS.from_documents(texts, embedding_model)
    db.save_local(db_path)
    print(f"Vector store created and saved at: {db_path}")

if __name__ == '__main__':
    # Ensure the output directory exists
    if not os.path.exists(os.path.dirname(DB_FAISS_PATH)):
        os.makedirs(os.path.dirname(DB_FAISS_PATH))

    documents = load_all_documents(DATA_PATH)
    texts = split_documents(documents)
    embedding_model = get_embedding_model()
    create_vector_store(texts, embedding_model, DB_FAISS_PATH)