from app.services.vector_service import query_articles
from openai import OpenAI
import os



def ask_rag(query: str):
    
    client = OpenAI(
        base_url="https://api.groq.com/openai/v1",
        api_key=os.getenv("GROQ_API_KEY")
    )
    
    # 1. Retrieve relevant documents
    results = query_articles(query)

    docs = results.get("documents", [[]])[0]

    # 2. Combine into context
    context = "\n".join(docs)

    # 3. Create prompt
    prompt = f"""
        You are an AI assistant that analyzes technology articles.

        INSTRUCTIONS:
        - Answer ONLY from the given context.
        - Do NOT add external knowledge.
        - If information is missing, say:
        "Not enough data available."

        - Also include:
        1. Key insights
        2. Important trends (if any)

        CONTEXT:
        {context}

        QUESTION:
        {query}

        FORMAT:
        - Answer:
        - Key Insights:
        """

    # 4. Send to LLM
    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {"role": "user", "content": prompt}
        ]
    )

    return response.choices[0].message.content