"""The optional language model. Environment variables or `.env` choose it, see `.env.example`."""

import json
import os


class LLMError(RuntimeError):
    """The model gave nothing usable."""


class OpenAICompatible:
    """Ollama, or any service or local server with this API and JSON-schema output."""

    def __init__(self, provider: str, model: str, seed: int) -> None:
        import openai

        self.model, self.settings = model, {}
        if provider == "ollama":
            address, key = os.getenv("OLLAMA_BASE_URL") or "http://127.0.0.1:11434/v1", "ollama"
            # Runs with another seed differ, and a small machine spends no minutes on thinking.
            self.settings = {"temperature": 0.5, "seed": seed, "reasoning_effort": "none"}
        else:
            address, key = os.getenv("OPENAI_BASE_URL") or None, None  # None: the client reads OPENAI_API_KEY
        self.client = openai.OpenAI(base_url=address, api_key=key, timeout=900)

    def complete(self, system: str, user: str, schema: dict) -> dict:
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            response_format={
                "type": "json_schema",
                "json_schema": {"name": "output", "schema": schema, "strict": True},
            },
            max_completion_tokens=1000,
            **self.settings,
        )
        choice = response.choices[0]
        if choice.finish_reason != "stop":
            raise LLMError(f"the model stopped with {choice.finish_reason!r}")
        return parse(choice.message.content)


class Claude:
    def __init__(self, provider: str, model: str, seed: int) -> None:
        import anthropic

        self.model, self.client = model, anthropic.Anthropic()

    def complete(self, system: str, user: str, schema: dict) -> dict:
        response = self.client.beta.messages.create(
            model=self.model,
            max_tokens=4000,
            system=system,
            messages=[{"role": "user", "content": user}],
            output_config={"effort": "low", "format": {"type": "json_schema", "schema": schema}},
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
        )
        if response.stop_reason != "end_turn":
            raise LLMError(f"the model stopped with {response.stop_reason!r}")
        return parse([block.text for block in response.content if block.type == "text"][-1])


def parse(text: str | None) -> dict:
    try:
        return json.loads(text or "")
    except json.JSONDecodeError as error:
        raise LLMError(f"the model did not write JSON: {text!r:.200}") from error


def connect(seed: int = 1) -> OpenAICompatible | Claude:
    from dotenv import find_dotenv, load_dotenv

    load_dotenv(find_dotenv(usecwd=True))
    providers = {"ollama": OpenAICompatible, "openai": OpenAICompatible, "anthropic": Claude}
    provider = os.getenv("LLM_PROVIDER") or "ollama"
    if provider not in providers:
        raise LLMError(f"LLM_PROVIDER is {provider!r}, expected one of {', '.join(providers)}")
    model = os.getenv("LLM_MODEL") or {"ollama": "qwen3.5:4b", "anthropic": "claude-opus-5-6"}.get(provider)
    if not model:
        raise LLMError("set LLM_MODEL to the model id of your provider")
    return providers[provider](provider, model, seed)
