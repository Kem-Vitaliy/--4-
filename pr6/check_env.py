"""Перевірити Gemini Embeddings та структуровану генерацію на пробному тексті."""
from app import embeddings, llm, schema
from app.documents import Chunk
from app.retrieval import Source


def main():
    question = "Скільки днів триває пробний період?"
    text = "Пробний період триває 14 днів."
    source = Source(1, 1.0, Chunk(text, "probe.md", {
        "title": "Пробний документ", "section": "Умови", "updated": "2026-11-26",
    }))
    try:
        vector = embeddings.embed_query(question)
        response = llm.generate(question, source.render())
        checked = schema.validate(response["raw"], [source])
        if not checked.found:
            raise ValueError("Пробна відповідь не містить джерела.")
    except (embeddings.EmbeddingError, llm.ModelError, ValueError) as error:
        print(f"Перевірка не пройшла: {type(error).__name__}")
        return 1
    print(f"{embeddings.MODEL_NAME}: {vector.size} вимірів")
    print(f"{response['model']}: структура та посилання перевірені")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
