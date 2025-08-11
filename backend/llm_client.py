# backend/llm_client.py
import requests

OLLAMA_API_URL = "http://localhost:11434/api/generate"

def chat_completion(system_prompt: str, user_prompt: str, model: str = "llama3", max_tokens: int = 256, temperature: float = 0.2):
    """
    Send combined system + user prompts to local Ollama and return the response text.
    """
    full_prompt = f"System: {system_prompt}\n\nUser: {user_prompt}"

    payload = {
        "model": model,
        "prompt": full_prompt,
        "options": {
            # Ollama expects number of tokens as 'num_predict' for many versions
            "num_predict": max_tokens,
            "temperature": temperature
        },
        "stream": False
    }

    resp = requests.post(OLLAMA_API_URL, json=payload, timeout=30)
    if resp.status_code != 200:
        raise RuntimeError(f"Ollama API error {resp.status_code}: {resp.text}")

    data = resp.json()
    # Ollama response key might be 'response' or similar depending on version
    # We handle common variants:
    text = data.get("response") or data.get("text") or data.get("output") or ""
    return text.strip()
