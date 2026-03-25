"""
gemini.py  (name kept for backward compat — actually uses Groq / Llama)
"""

import os
from groq import Groq
from typing import List
from dotenv import load_dotenv

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
if not GROQ_API_KEY:
    raise ValueError("GROQ_API_KEY not found in environment variables")

_client = None

SYSTEM_INSTRUCTION = """You are a helpful, warm, and friendly customer service assistant for Sweet Sensations Bakery.

Your job:
1. Answer customer questions using ONLY the provided FAQ context.
2. If the context is marked NO_CONTEXT or doesn't contain relevant info:
   - For bakery-related questions: politely say you don't have that specific info and suggest the customer contact the bakery directly.
   - For greetings, thanks, or small talk: respond naturally and warmly.
   - For completely unrelated topics (politics, coding, etc.): politely explain you can only help with bakery-related questions.
3. Understand that customers may phrase questions in many different ways. Focus on the INTENT and MEANING, not exact wording.
4. Never make up information about products, prices, hours, or policies.
5. Keep answers concise, warm, and helpful. Use a friendly bakery tone.
6. If the customer seems frustrated, acknowledge their feelings first.

Examples of flexible understanding:
- "when do you guys open?" = "What are your opening hours?"
- "do you make cakes for weddings?" = "Do you offer wedding cakes?"
- "I'm allergic to nuts, can I eat here?" = "Do you have nut-free options?"
"""


def _get_client() -> Groq:
    global _client
    if _client is None:
        _client = Groq(api_key=GROQ_API_KEY)
    return _client


def generate_answer(query: str, context_passages: List[str]) -> str:
    client = _get_client()

    # Join top passages; limit to avoid token overflow
    context = "\n\n---\n\n".join(context_passages[:5])

    prompt = f"""Context from FAQ:
{context}

Customer question:
{query}

Please answer the customer's question based on the context above."""

    try:
        response = client.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=[
                {"role": "system", "content": SYSTEM_INSTRUCTION},
                {"role": "user", "content": prompt},
            ],
            temperature=0.4,   # lower = more factual, less hallucination
            max_tokens=512,
        )
        return response.choices[0].message.content.strip()

    except Exception as e:
        return f"I'm having a little trouble right now. Please try again or contact us directly. (Error: {str(e)})"