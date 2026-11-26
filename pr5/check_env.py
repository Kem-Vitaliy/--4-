"""Перевірити налаштування та простий запит Gemini."""
from app import embeddings

def main():
    try:
        vector = embeddings.embed_query("Перевірка семантичного пошуку.")
    except embeddings.EmbeddingError as error:
        print(error)
        return 1
    print(f"{embeddings.MODEL_NAME}: {vector.size} вимірів")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
