from fastapi import FastAPI
from openai import OpenAI
from app.services.news_service import fetch_articles
from dotenv import load_dotenv
from app.services.vector_service import store_articles, query_articles, get_all_articles, get_existing_urls, reset_db, search_articles, get_sources
from app.services.rag_service import ask_rag
from app.services.filter_service import filter_technical, basic_filter, is_technical
import os

app = FastAPI()

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

client = OpenAI(
    base_url="https://api.groq.com/openai/v1",
    api_key=GROQ_API_KEY
)

@app.get("/")
def home():
    return {"message": "InsightMesh API running"}

@app.get("/ask")
def ask():
    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {"role": "user", "content": "Summarize latest AI trends"}
        ]
    )

    return {
        "response": response.choices[0].message.content
    }
    

@app.get("/articles")
def get_articles():
    return fetch_articles()

@app.get("/store")
def store():
    # Step 1: Fetch raw articles from News API
    articles = fetch_articles()

    # Step 2: Deduplicate — remove articles already in the DB
    # Do this BEFORE filtering so we don't waste LLM calls on known articles
    existing_urls = get_existing_urls()
    new_articles = [a for a in articles if a["url"] not in existing_urls]
    duplicates_skipped = len(articles) - len(new_articles)

    if not new_articles:
        return {"message": "All fetched articles already exist in DB. Nothing new stored."}

    # Step 3: Filter — basic keyword check + LLM classification (only on new articles)
    # basic_filter runs first (free), then LLM (paid/quota) — cheap before expensive
    technical_articles = filter_technical(new_articles)

    if not technical_articles:
        return {"message": "No technical articles found after filtering. Nothing stored."}

    # Step 4: Store only new technical articles
    store_articles(technical_articles)

    return {
        "fetched": len(articles),
        "duplicates_skipped": duplicates_skipped,
        "passed_filter": len(technical_articles),
        "stored": len(technical_articles)
    }

@app.get("/search")
def search(q: str):
    # Returns clean [{text, url, score}] instead of raw ChromaDB structure
    return search_articles(q)

@app.get("/debug-data")
def debug_data():
    # Raw dump — everything in the DB (can be verbose)
    return get_all_articles()


@app.get("/debug-clean")
def debug_clean():
    """
    Human-readable view of what's stored.
    Shows first 200 chars of each document + its source URL.
    Use this to verify your filter is working correctly.
    """
    data = get_all_articles()
    output = []
    for i in range(len(data.get("documents", []))):
        output.append({
            "text": data["documents"][i][:200],
            "url": data["metadatas"][i].get("url", "N/A")
        })
    return output


@app.get("/stats")
def stats():
    """How many documents are currently stored in the vector DB."""
    data = get_all_articles()
    return {"total_documents": len(data.get("documents", []))}


@app.get("/reset-db")
def reset_db_endpoint():
    """
    Clears ALL documents from the vector DB.
    Use this when you want to start fresh — e.g., after improving your filter.
    Recommended workflow: /reset-db → /store → /debug-clean → /ask-rag
    """
    deleted = reset_db()
    return {"message": f"Database cleared. {deleted} documents removed."}


@app.get("/dry-run")
def dry_run():
    """
    Runs the full pipeline but stores NOTHING.
    Use this to preview what /store would do — tune your query and filters
    without polluting the DB.
    """
    articles = fetch_articles()
    existing_urls = get_existing_urls()

    result = {
        "fetched": len(articles),
        "duplicates_skipped": 0,
        "basic_filter_dropped": 0,
        "llm_filter_dropped": 0,
        "would_store": 0,
        "articles": []
    }

    for article in articles:
        # Stage 1: dedup
        if article["url"] in existing_urls:
            result["duplicates_skipped"] += 1
            continue

        # Stage 2: keyword check
        if not basic_filter(article):
            result["basic_filter_dropped"] += 1
            continue

        # Stage 3: LLM classification
        article_text = f"{article.get('title', '')} {article.get('description', '')}"
        if not is_technical(article_text):
            result["llm_filter_dropped"] += 1
            continue

        result["would_store"] += 1
        result["articles"].append({
            "title": article["title"],
            "url": article["url"]
        })

    return result


@app.get("/sources")
def sources():
    """
    Shows how many articles came from each domain.
    Useful for checking if your DB is diverse or over-relying on one source.
    """
    return get_sources()


@app.get("/ask-rag")
def ask_rag_api(q: str):
    answer = ask_rag(q)
    return {"answer": answer}