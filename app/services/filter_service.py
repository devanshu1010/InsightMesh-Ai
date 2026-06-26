from openai import OpenAI
import os


# ---------------------------------------------------------------------------
# LAYER 1: Fast keyword-based pre-filter (no API call, runs instantly)
# Why? Calling the LLM for every article costs time and API quota.
# We first remove obvious non-technical articles with a simple keyword check,
# then only send the survivors to the LLM for precise classification.
# ---------------------------------------------------------------------------

TECHNICAL_KEYWORDS = [
    "model", "AI", "ML", "neural", "LLM", "algorithm",
    "framework", "training", "dataset", "inference", "transformer",
    "machine learning", "deep learning", "generative", "open source"
]

def basic_filter(article: dict) -> bool:
    """
    Returns True if at least one technical keyword appears in title or description.
    This is a cheap first-pass — it removes obvious business/finance articles
    before we spend an LLM call on them.
    """
    text = (article.get("title") or "") + " " + (article.get("description") or "")
    text_lower = text.lower()
    return any(keyword.lower() in text_lower for keyword in TECHNICAL_KEYWORDS)


# ---------------------------------------------------------------------------
# LAYER 2: LLM-based deep classification (runs only on keyword-passing articles)
# ---------------------------------------------------------------------------


def is_technical(article_text: str) -> bool:
    """
    Uses Groq LLM to classify whether an article is TECHNICAL or BUSINESS.
    Returns True if TECHNICAL, False if BUSINESS or unclear.

    Why LLM classification?
    - Rule-based keyword filters (e.g. "if 'AI' in text") are brittle.
    - LLMs understand context: an article about "AI startup raises $100M" is
      BUSINESS even though it contains the word 'AI'.
    """

    client = OpenAI(
        base_url="https://api.groq.com/openai/v1",
        api_key=os.getenv("GROQ_API_KEY")
    )

    prompt = f"""Classify this content:

Content:
{article_text}

Return ONLY one word:
TECHNICAL or BUSINESS"""

    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {"role": "user", "content": prompt}
        ],
        # Low temperature = more deterministic / consistent classification
        temperature=0.0,
        max_tokens=5  # We only need one word back — saves tokens and is faster
    )

    result = response.choices[0].message.content.strip().upper()

    # Defensive check: model should return exactly TECHNICAL or BUSINESS
    # If it returns anything else (e.g. "I think this is TECHNICAL"), we check
    # if TECHNICAL appears anywhere in the response
    return "TECHNICAL" in result


def filter_technical(articles: list) -> list:
    """
    Takes a list of article dicts (with 'title' and 'description').
    Returns only the articles classified as TECHNICAL.

    Two-stage pipeline:
      Stage 1 — basic_filter()  : fast keyword check (no API call)
      Stage 2 — is_technical()  : LLM deep classification (API call)

    Why two stages?
    - Running the LLM on every article is slow and burns API quota.
    - basic_filter knocks out obvious junk first so LLM only sees candidates.
    """

    technical_articles = []

    for article in articles:
        # Stage 1: keyword check
        if not basic_filter(article):
            print(f"[BASIC FILTER - SKIPPED] {article.get('title')}")
            continue

        # Stage 2: LLM classification
        article_text = f"{article.get('title', '')} {article.get('description', '')}"
        if is_technical(article_text):
            technical_articles.append(article)
        else:
            print(f"[LLM FILTER - BUSINESS] {article.get('title')}")

    print(f"[FILTER RESULT] {len(technical_articles)}/{len(articles)} articles passed as TECHNICAL")
    return technical_articles
