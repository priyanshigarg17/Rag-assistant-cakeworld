import os
from groq import Groq
from typing import List
from dotenv import load_dotenv

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

if not GROQ_API_KEY:
    raise ValueError("GROQ_API_KEY not found in environment variables")

_client = None

SYSTEM_INSTRUCTION = (
    "You are a helpful and friendly customer service assistant for Sweet Sensations Bakery. "
    "Answer questions based ONLY on the provided context from the FAQ. "
    "If the context does not contain enough information, politely say so and suggest "
    "the customer contact us directly. Keep answers concise, warm, and helpful. "
    "Do not make up information."
)

def _get_client() -> Groq:
    global _client
    if _client is None:
        _client = Groq(api_key=GROQ_API_KEY)
    return _client


def generate_answer(query: str, context_passages: List[str]) -> str:
    client = _get_client()

    context = "\n\n---\n\n".join(context_passages[:3])

    prompt = f"""Context:
{context}

Question:
{query}
"""

    try:
        response = client.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=[
                {"role": "system", "content": SYSTEM_INSTRUCTION},
                {"role": "user", "content": prompt},
            ],
            temperature=0.7,
        )
        return response.choices[0].message.content

    except Exception as e:
        return f"Error generating answer: {str(e)}"