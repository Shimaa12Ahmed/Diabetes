import os

from dotenv import load_dotenv

load_dotenv()

PRIMARY_MODEL = os.getenv("PRIMARY_MODEL", "openai/gpt-oss-20b")
FALLBACK_MODEL = os.getenv("FALLBACK_MODEL", "gemini-2.5-flash")


def get_primary_llm():
    from langchain_groq import ChatGroq
    return ChatGroq(model=PRIMARY_MODEL, temperature=0, max_retries=1)


def get_fallback_llm():
    from langchain_google_genai import ChatGoogleGenerativeAI
    return ChatGoogleGenerativeAI(model=FALLBACK_MODEL, temperature=0, max_retries=1)


def get_llms():
    """Returns (primary, fallback). A missing fallback key only disables the fallback."""
    primary = get_primary_llm()
    try:
        fallback = get_fallback_llm() if os.getenv("GOOGLE_API_KEY") else None
    except Exception:
        fallback = None
    return primary, fallback