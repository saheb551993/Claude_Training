"""Smoke test: confirm the configured LLM answers. Usage: python backend/scripts/check_llm.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from langchain_openai import ChatOpenAI  # noqa: E402

from app.config import get_settings  # noqa: E402


def main() -> int:
    s = get_settings()
    if not s.openrouter_api_key.get_secret_value():
        print("OPENROUTER_API_KEY is empty - set it in .env")
        return 1
    llm = ChatOpenAI(
        model=s.llm_model,
        base_url=s.openrouter_base_url,
        api_key=s.openrouter_api_key,
        max_tokens=20,
        temperature=0,
    )
    resp = llm.invoke("Reply with exactly: OK")
    usage = resp.usage_metadata or {}
    print(f"model={s.llm_model} reply={resp.content!r} usage={usage}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
