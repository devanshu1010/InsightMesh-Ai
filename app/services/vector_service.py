import chromadb
from chromadb.config import Settings
import hashlib

client = chromadb.Client(
    Settings(persist_directory="./chroma_db")
)

collection = client.get_or_create_collection(name="articles")


def store_articles(articles):
    documents = []
    metadatas = []
    ids = []

    for i, article in enumerate(articles):
        text = f"{article['title']} {article['description']}"

        # Use a hash of the URL as the ID so:
        # 1. The same article is never stored twice (deduplication)
        # 2. IDs don't reset to 0,1,2 every time /store is called
        article_id = hashlib.md5(article["url"].encode()).hexdigest()

        documents.append(text)
        metadatas.append({"url": article["url"]})
        ids.append(article_id)

    collection.add(
        documents=documents,
        metadatas=metadatas,
        ids=ids
    )
    
def query_articles(query):
    results = collection.query(
        query_texts=[query],
        n_results=3
    )

    return results

def get_all_articles():
    return collection.get()


def search_articles(query: str) -> list:
    """
    Runs a semantic search and returns clean, readable results.
    Instead of raw ChromaDB nested arrays, returns a flat list of dicts.

    score = 1 - distance
    ChromaDB returns L2 distance (lower = closer).
    We flip it so higher score = more relevant — easier to reason about.
    """
    results = collection.query(
        query_texts=[query],
        n_results=3
    )

    docs = results.get("documents", [[]])[0]
    metas = results.get("metadatas", [[]])[0]
    distances = results.get("distances", [[]])[0]

    output = []
    for i in range(len(docs)):
        output.append({
            "text": docs[i][:200],
            "url": metas[i].get("url", "N/A"),
            "score": round(1 - distances[i], 4)
        })

    return output


def get_sources() -> dict:
    """
    Returns a count of how many articles came from each domain.
    Useful for spotting if your DB is over-relying on one source.
    Example: {"techcrunch.com": 4, "arxiv.org": 3}
    """
    from collections import Counter

    data = collection.get()
    domains = []

    for meta in data.get("metadatas", []):
        if meta and meta.get("url"):
            # "https://techcrunch.com/article" → split by "/" → index 2 = domain
            domain = meta["url"].split("/")[2]
            domains.append(domain)

    return dict(Counter(domains))


def get_existing_urls() -> set:
    """
    Returns a set of all URLs already stored in the vector DB.
    Used for deduplication — if an article's URL is already here,
    we skip it instead of storing a duplicate.
    """
    data = collection.get()
    urls = set()
    if data and "metadatas" in data:
        for meta in data["metadatas"]:
            if meta and meta.get("url"):
                urls.add(meta["url"])
    return urls


def reset_db():
    """
    Deletes all documents from the collection.
    Useful when you want to start fresh with better-quality data.
    WARNING: This cannot be undone.
    """
    data = collection.get()
    if data and data.get("ids"):
        collection.delete(ids=data["ids"])
    return len(data.get("ids", []))