from functools import cache

from dotenv import load_dotenv
from openai import OpenAI


@cache
def get_client() -> OpenAI:
    """Defer credential checks until a provider call is needed."""
    load_dotenv()
    return OpenAI()
