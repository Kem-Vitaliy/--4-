"""Колекція документів: читання, метадані, поділ на фрагменти.

Це єдине місце, яке знає, як влаштовані файли в `docs/`: де в них
метадані, як розмічено текст, за якими межами його ділити. Решта
застосунку працює з готовими фрагментами (`Chunk`) і не читає файлів.

Розбір блоку метаданих реалізовано: це формат файлів, а не предмет
роботи. Поділ на фрагменти — заготовка: розмір, межі, перекриття і те,
що саме потрапляє в кожен фрагмент, — рішення з розділу 2 практичної
роботи.
"""

import os
import re
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parents[1] / ".env")

DOCS_DIR = Path(__file__).parent.parent / "docs"

# Параметри поділу — відправна точка, а не рекомендація. У чому їх
# рахувати (символи, слова, токени моделі) і як застосовувати, коли
# ділите за заголовками, — ваше рішення.
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "600"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "100"))


@dataclass
class Chunk:
    """Фрагмент документа — одиниця індексування й пошуку.

    `text` — те, що перетворюється на вектор і показується в результатах.
    `source` — імʼя файлу, з якого взято фрагмент.
    `metadata` — поля з блоку метаданих файлу (title, category, product,
    audience, updated, status) плюс те, що ви вирішите додати самі:
    заголовок розділу, порядковий номер фрагмента, позицію в документі.
    Фільтри пошуку працюють саме з цим словником.
    """

    text: str
    source: str
    metadata: dict = field(default_factory=dict)


def parse_front_matter(raw: str) -> tuple[dict, str]:
    """Відокремити блок метаданих від тексту документа.

    Блок — рядки `ключ: значення` між двома рядками `---` на початку
    файлу. Повертає словник метаданих і решту тексту. Порожні значення
    (`product:` без нічого) стають порожнім рядком. Якщо блоку немає —
    порожній словник і текст як є.
    """
    lines = raw.splitlines()
    if not lines or lines[0].strip() != "---":
        return {}, raw
    metadata: dict = {}
    for i, line in enumerate(lines[1:], start=1):
        if line.strip() == "---":
            body = "\n".join(lines[i + 1:]).lstrip("\n")
            return metadata, body
        if ":" in line:
            key, _, value = line.partition(":")
            metadata[key.strip()] = value.strip()
    return {}, raw


def load_documents(docs_dir: Path = DOCS_DIR) -> list[tuple[str, dict, str]]:
    """Прочитати всі документи колекції.

    Повертає список трійок (імʼя файлу, метадані, текст) для кожного
    `*.md` у папці, крім `README.md` — він описує колекцію, а не є її
    частиною. Порядок — за іменем файлу, щоб індекс будувався однаково
    від запуску до запуску.
    """
    documents = []
    for path in sorted(docs_dir.glob("*.md")):
        if path.name.lower() == "readme.md":
            continue
        metadata, body = parse_front_matter(path.read_text(encoding="utf-8"))
        documents.append((path.name, metadata, body))
    return documents


def split(text: str, source: str, metadata: dict) -> list[Chunk]:
    """Ділити за заголовками й переважно за повними рядками."""
    if not 0 <= CHUNK_OVERLAP < CHUNK_SIZE:
        raise ValueError("Потрібно 0 <= CHUNK_OVERLAP < CHUNK_SIZE.")
    title = metadata.get("title") or source
    section = ""
    lines = []
    chunks = []

    def append_section():
        body = "\n".join(lines).strip()
        prefix = "\n".join(dict.fromkeys(part for part in (title, section) if part))
        table = next(
            ("\n".join(match.group().splitlines()) for match in re.finditer(r"(?m)^\|.+\|\n^\|[ :|\-]+\|$", body)),
            "",
        )
        offset = 0
        while offset < len(body):
            continuation = table if table and offset > body.find(table) + len(table) and body[offset:].lstrip().startswith("|") else ""
            context = "\n".join(part for part in (prefix, continuation) if part)
            limit = CHUNK_SIZE - len(context) - 2
            if limit <= CHUNK_OVERLAP:
                raise ValueError("CHUNK_SIZE замалий для заголовка й перекриття.")
            end = min(offset + limit, len(body))
            if end < len(body):
                for separator in ("\n\n", "\n", " "):
                    boundary = body.rfind(separator, offset + limit // 2, end)
                    if boundary != -1:
                        end = boundary
                        break
            excerpt = body[offset:end].strip()
            if excerpt:
                chunks.append(Chunk(
                    f"{context}\n\n{excerpt}", source,
                    {**metadata, "section": section, "chunk": len(chunks) + 1},
                ))
            if end == len(body):
                break
            if table and end > body.find(table) and body[end:].lstrip().startswith("|"):
                offset = end
            else:
                offset = max(offset + 1, end - min(CHUNK_OVERLAP, (end - offset) // 2))
                while offset < end and not body[offset - 1].isspace():
                    offset += 1

    for line in text.splitlines():
        heading = re.match(r"^#{1,6}\s+(.+)$", line)
        if heading:
            append_section()
            section = heading.group(1).strip()
            lines.clear()
        else:
            lines.append(line)
    append_section()
    return chunks


def load_chunks(docs_dir: Path = DOCS_DIR) -> list[Chunk]:
    """Прочитати колекцію й повернути всі її фрагменти."""
    chunks: list[Chunk] = []
    for source, metadata, body in load_documents(docs_dir):
        chunks.extend(split(body, source, metadata))
    return chunks
