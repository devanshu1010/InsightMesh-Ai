import requests
import os

def fetch_articles():
    NEWS_API_KEY = os.getenv("NEWS_API_KEY")

    query = "machine learning OR deep learning OR LLM OR AI model OR neural network OR open source AI OR AI research OR generative AI"

    url = f"https://newsapi.org/v2/everything?q={query}&language=en&sortBy=publishedAt&pageSize=10&apiKey={NEWS_API_KEY}"
    
    response = requests.get(url)
    data = response.json()

    if data.get("status") != "ok":
        return {"error": data}

    articles = []

    for item in data.get("articles", []):
        articles.append({
            "title": item["title"],
            "description": item["description"],
            "url": item["url"]
        })

    return articles

