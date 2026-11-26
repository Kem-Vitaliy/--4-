"""Текстові ембедінги Gemini для пошуку документів."""
from functools import lru_cache
import os
from pathlib import Path
from time import sleep

import httpx
import numpy as np
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parents[1] / ".env")
MODEL_NAME = os.getenv("EMBEDDING_MODEL", "gemini-embedding-001")
DIMENSIONS = int(os.getenv("EMBEDDING_DIMENSIONS", "768"))
BATCH_SIZE = 12


class EmbeddingError(RuntimeError):
    pass


@lru_cache(maxsize=1)
def get_model() -> httpx.Client:
    key = os.getenv("LLM_API_KEY")
    if not key:
        raise EmbeddingError("Додайте LLM_API_KEY у файл .env.")
    return httpx.Client(
        base_url="https://generativelanguage.googleapis.com/v1beta/",
        headers={"x-goog-api-key": key},
        timeout=35,
    )


def encode(texts: list[str], task: str) -> np.ndarray:
    model = f"models/{MODEL_NAME}"
    vectors = []
    for start in range(0, len(texts), BATCH_SIZE):
        group = texts[start:start + BATCH_SIZE]
        requests = [
            {"model": model, "content": {"parts": [{"text": text}]},
             "taskType": task, "outputDimensionality": DIMENSIONS}
            for text in group
        ]
        try:
            client = get_model()
            for attempt in range(5):
                response = client.post(f"{model}:batchEmbedContents", json={"requests": requests})
                if response.status_code not in (429, 500, 502, 503, 504) or attempt == 4:
                    break
                sleep(3 * (2 ** attempt))
            response.raise_for_status()
            values = [item["values"] for item in response.json()["embeddings"]]
            if len(values) != len(group):
                raise ValueError("unexpected batch size")
            vectors.extend(values)
        except httpx.HTTPStatusError as error:
            raise EmbeddingError(f"Gemini не обробив запит (HTTP {error.response.status_code}).") from error
        except httpx.RequestError as error:
            raise EmbeddingError("Gemini недоступний або перевищено час очікування.") from error
        except (KeyError, TypeError, ValueError) as error:
            raise EmbeddingError("Gemini повернув некоректні ембедінги.") from error
    return np.asarray(vectors, dtype=np.float32).reshape(len(texts), DIMENSIONS)


def embed_passages(texts: list[str]) -> np.ndarray:
    return encode(texts, "RETRIEVAL_DOCUMENT")


def embed_query(text: str) -> np.ndarray:
    return encode([text], "RETRIEVAL_QUERY")[0]
