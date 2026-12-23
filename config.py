import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

API_KEY = os.getenv("OPENAI_API_KEY")
BASE_URL = os.getenv("OPENAI_BASE_URL")
MODEL_NAME = os.getenv("OPENAI_MODEL")

if not API_KEY:
    raise ValueError("OPENAI_API_KEY is missing from .env")

if not BASE_URL:
    raise ValueError("OPENAI_BASE_URL is missing from .env")

if not MODEL_NAME:
    raise ValueError("OPENAI_MODEL is missing from .env")

client = OpenAI(
    api_key=API_KEY,
    base_url=BASE_URL,
    timeout=30.0,
    max_retries=1
)