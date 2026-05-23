import json, time
from pathlib import Path
import chromadb
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction

CHUNKS_PATH = Path("chunks.json")
DB_PATH     = Path("chroma_db")
COLLECTION  = "tn_colleges"
MODEL_NAME  = "all-MiniLM-L6-v2"
BATCH_SIZE  = 64


def main():
    print(f"Loading {CHUNKS_PATH} ...")
    with open(CHUNKS_PATH, encoding="utf-8") as f:
        chunks = json.load(f)
    print(f"Loaded {len(chunks)} chunks.\n")

    print(f"Loading embedding model: {MODEL_NAME} ...")
    ef = SentenceTransformerEmbeddingFunction(model_name=MODEL_NAME)
    print("  Model ready.\n")

    client = chromadb.PersistentClient(path=str(DB_PATH))

    # Always delete and recreate — ensures clean index
    try:
        client.delete_collection(COLLECTION)
        print(f"Deleted existing '{COLLECTION}' collection.")
    except Exception:
        pass

    collection = client.create_collection(
        name=COLLECTION,
        embedding_function=ef,
        metadata={"hnsw:space": "cosine"},
    )
    print(f"Created collection '{COLLECTION}'.\n")

    total, inserted, start = len(chunks), 0, time.time()

    for batch_start in range(0, total, BATCH_SIZE):
        batch     = chunks[batch_start : batch_start + BATCH_SIZE]
        ids       = [c["chunk_id"] for c in batch]
        documents = [c["text"]     for c in batch]
        metadatas = []
        for c in batch:
            metadata = {
                "college_name": c.get("college_name", "Unknown"),
                "chunk_type": c.get("chunk_type", "unknown"),
            }
            metadata.update({
                k: str(v) if not isinstance(v, (int, float, bool)) else v
                for k, v in c["metadata"].items()
            })
            metadatas.append(metadata)

        collection.upsert(ids=ids, documents=documents, metadatas=metadatas)
        inserted += len(batch)
        pct      = (inserted / total) * 100
        elapsed  = time.time() - start
        print(f"  [{pct:5.1f}%] {inserted}/{total}  ({elapsed:.0f}s)")

    elapsed = time.time() - start
    print(f"\n{'='*50}")
    print(f"  INDEXING COMPLETE")
    print(f"{'='*50}")
    print(f"  Chunks indexed   : {inserted}")
    print(f"  Time             : {elapsed:.1f}s")
    print(f"  Model            : {MODEL_NAME}  (384-dim dense)")
    print(f"  Similarity       : cosine")
    print(f"  DB path          : ./{DB_PATH}/")
    print(f"{'='*50}")

if __name__ == "__main__":
    main()