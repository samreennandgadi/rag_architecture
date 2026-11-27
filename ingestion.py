
import os
import pymupdf as fitz
import pytesseract
import chromadb

from PIL import Image
from sentence_transformers import SentenceTransformer

DATA_DIR = "documents"
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

DB_DIR = str(
    BASE_DIR / "database" / "chroma_test"
)

# Load embedding model
embedding_model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)

# Create persistent vector database
client = chromadb.PersistentClient(
    path=DB_DIR
)

collection = client.get_or_create_collection(
    name="enterprise_documents"
)


def extract_pdf(path):
    document = fitz.open(path)
    pages = []

    for page_number, page in enumerate(document):
        text = page.get_text().strip()

        # OCR fallback for scanned pages
        if not text:
            pix = page.get_pixmap(dpi=200)
            image = Image.frombytes(
                "RGB",
                [pix.width, pix.height],
                pix.samples
            )
            text = pytesseract.image_to_string(image)

        pages.append({
            "text": text,
            "page": page_number + 1
        })

    return pages


def extract_text(path):
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def chunk_text(text, size=700, overlap=100):
    chunks = []
    start = 0

    while start < len(text):
        end = start + size
        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        start += size - overlap

    return chunks


def ingest_documents():
    ids = []
    texts = []
    metadatas = []

    for root, _, files in os.walk(DATA_DIR):

        for filename in files:

            path = os.path.join(root, filename)
            ext = os.path.splitext(filename)[1].lower()

            if ext == ".pdf":
                pages = extract_pdf(path)
            elif ext in [".txt", ".md"]:
                pages = [{
                    "text": extract_text(path),
                    "page": 1
                }]
            else:
                continue

            source_type = os.path.basename(root)

            for page_data in pages:

                chunks = chunk_text(page_data["text"])

                for index, chunk in enumerate(chunks):

                    chunk_id = (
                        f"{filename}_{page_data['page']}_{index}"
                    )

                    # Assign access based on document folder
                    department = (
                        "HR" if "hr" in filename.lower()
                        or "employee" in filename.lower()
                        else "Engineering"
                    )

                    ids.append(chunk_id)
                    texts.append(chunk)

                    metadatas.append({
                        "filename": filename,
                        "source": source_type,
                        "page": page_data["page"],
                        "department": department
                    })

    if not texts:
        print("No documents found.")
        return

    embeddings = embedding_model.encode(
        texts,
        normalize_embeddings=True
    ).tolist()

    collection.upsert(
        ids=ids,
        documents=texts,
        embeddings=embeddings,
        metadatas=metadatas
    )

    print(f"Ingested {len(texts)} chunks.")


if __name__ == "__main__":
    ingest_documents()
