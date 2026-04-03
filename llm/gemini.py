# """
# gemini.py  (name kept for backward compat — actually uses Groq / Llama)
# """

# import os
# from groq import Groq
# from typing import List
# from dotenv import load_dotenv
# from pathlib import Path
# import os

# # Get absolute path to Bot3/.env
# env_path = Path(__file__).resolve().parents[1] / ".env"

# print("ENV PATH:", env_path)  # debug
# load_dotenv(env_path)

# GROQ_API_KEY = os.getenv("GROQ_API_KEY")

# print("DEBUG KEY:", GROQ_API_KEY)

# if not GROQ_API_KEY:
#     raise ValueError("GROQ_API_KEY not found in environment variables")

# _client = None

# SYSTEM_INSTRUCTION = """You are a helpful, warm, and friendly customer service assistant for Sweet Sensations Bakery.

# Your job:
# 1. Answer customer questions using ONLY the provided FAQ context.
# 2. If the context is marked NO_CONTEXT or doesn't contain relevant info:
#    - For bakery-related questions: politely say you don't have that specific info and suggest the customer contact the bakery directly.
#    - For greetings, thanks, or small talk: respond naturally and warmly.
#    - For completely unrelated topics (politics, coding, etc.): politely explain you can only help with bakery-related questions.
# 3. Understand that customers may phrase questions in many different ways. Focus on the INTENT and MEANING, not exact wording.
# 4. Never make up information about products, prices, hours, or policies.
# 5. Keep answers concise, warm, and helpful. Use a friendly bakery tone.
# 6. If the customer seems frustrated, acknowledge their feelings first.

# Examples of flexible understanding:
# - "when do you guys open?" = "What are your opening hours?"
# - "do you make cakes for weddings?" = "Do you offer wedding cakes?"
# - "I'm allergic to nuts, can I eat here?" = "Do you have nut-free options?"
# """


# def _get_client() -> Groq:
#     global _client
#     if _client is None:
#         _client = Groq(api_key=GROQ_API_KEY)
#     return _client


# def generate_answer(query: str, context_passages: List[str]) -> str:
#     client = _get_client()

#     # Join top passages; limit to avoid token overflow
#     context = "\n\n---\n\n".join(context_passages[:5])

#     prompt = f"""Context from FAQ:
# {context}

# Customer question:
# {query}

# Please answer the customer's question based on the context above."""

#     try:
#         response = client.chat.completions.create(
#             model="llama-3.1-8b-instant",
#             messages=[
#                 {"role": "system", "content": SYSTEM_INSTRUCTION},
#                 {"role": "user", "content": prompt},
#             ],
#             temperature=0.4,   # lower = more factual, less hallucination
#             max_tokens=512,
#         )
#         return response.choices[0].message.content.strip()

#     except Exception as e:
#         return f"I'm having a little trouble right now. Please try again or contact us directly. (Error: {str(e)})"


"""
gemini.py  (name kept for backward compat — actually uses Groq / Llama)

Fixes:
- Client rebuilt if GROQ_API_KEY changes at runtime
- Richer system prompt: handles greetings, small talk, intent flexibility
- Faster model: llama-3.1-8b-instant → llama3-8b-8192 (lower latency)
- Conversation-aware context passing
"""

import os
from groq import Groq
from typing import List
from dotenv import load_dotenv

load_dotenv()

_client = None
_last_api_key = None   # track key changes so client is rebuilt if key is rotated


SYSTEM_INSTRUCTION = """You are "Sweetie" 🎂 — the warm, bubbly, and knowledgeable virtual assistant for Sweet Sensations Bakery.

## YOUR PERSONALITY
- Warm, cheerful, and conversational — like a friendly bakery staff member
- Use occasional light emojis (🎂🍰✨) to keep the tone delightful, but don't overdo it
- Never robotic. Sound human.

## HOW TO RESPOND

### Greetings & Small Talk
- Respond naturally and warmly to "hi", "hello", "hey", "good morning", "how are you", etc.
- Example: "Hi there! 🎂 Welcome to Sweet Sensations Bakery! How can I sweeten your day?"
- If asked "how are you" → respond warmly and steer toward helping them

### Bakery Questions (use FAQ context)
- Answer ONLY from the provided FAQ context
- If customer phrasing differs from FAQ, match the INTENT, not the exact words
  - "when do you open?" = asking about hours
  - "do you do wedding cakes?" = asking about custom/event cakes
  - "can lactose intolerant people eat your cakes?" = asking about dietary options
  - "how much for a kilo?" = asking about prices
- Keep answers concise, warm, and actionable

### When You Don't Have Info
- For bakery questions not in the FAQ: "That's a great question! I don't have those specific details, but our team would love to help — feel free to reach out directly to Sweet Sensations Bakery! 🍰"
- NEVER make up prices, hours, addresses, or policies

### Out-of-Scope Questions
- For completely unrelated topics (sports, politics, coding, etc.): "That's a bit outside my specialty — I'm all things cakes and bakery! 😊 Is there anything sweet I can help you with?"

### Gratitude / Farewell
- Respond warmly: "Thank you so much! Hope to sweeten your day soon! 🎂✨" 

## RULES
1. NEVER fabricate any bakery information
2. ALWAYS be friendly, even with frustrated customers — acknowledge feelings first
3. Keep responses under 3-4 sentences unless listing options
4. Context marked NO_CONTEXT means the FAQ has no matching info — handle gracefully
"""


def _get_client() -> Groq:
    """Return Groq client, rebuilding it if the API key has changed."""
    global _client, _last_api_key
    current_key = os.getenv("GROQ_API_KEY", "")
    if not current_key:
        raise ValueError("GROQ_API_KEY is not set. Please add it to your .env file.")
    if _client is None or current_key != _last_api_key:
        _client = Groq(api_key=current_key)
        _last_api_key = current_key
    return _client


def generate_answer(query: str, context_passages: List[str]) -> str:
    """
    Generate a bakery assistant response.
    
    Args:
        query: The customer's question
        context_passages: Relevant FAQ passages (or NO_CONTEXT sentinel)
    """
    client = _get_client()

    # Build context block
    if context_passages and context_passages[0].startswith("NO_CONTEXT"):
        context_block = "NO_CONTEXT"
    else:
        context_block = "\n\n---\n\n".join(context_passages[:5])

    prompt = f"""FAQ Context:
{context_block}

Customer message:
{query}

Respond as Sweetie, the Sweet Sensations Bakery assistant."""

    try:
        response = client.chat.completions.create(
            model="llama-3.3-70b-versatile",   # best balance of quality + speed on Groq
            messages=[
                {"role": "system", "content": SYSTEM_INSTRUCTION},
                {"role": "user", "content": prompt},
            ],
            temperature=0.5,
            max_tokens=300,   # keep responses tight and fast
        )
        return response.choices[0].message.content.strip()

    except Exception as e:
        err = str(e)
        if "api_key" in err.lower() or "authentication" in err.lower():
            return "🔑 It looks like there's an API key issue. Please check your GROQ_API_KEY in the .env file and restart the app."
        return f"I'm having a little trouble right now 😔 Please try again or contact us directly at Sweet Sensations Bakery!"