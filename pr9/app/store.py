"""Довговічний стан звернень і журнал виконаних дій у SQLite."""
import json
import os
import sqlite3
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path

from dotenv import load_dotenv

from .state import Run, Step

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")
RUNS_DIR = Path(os.getenv("RUNS_DIR", str(ROOT / "runs")))


@contextmanager
def transaction():
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(RUNS_DIR / "workflow.sqlite3", timeout=10)
    try:
        db.execute("CREATE TABLE IF NOT EXISTS runs (id TEXT PRIMARY KEY, status TEXT NOT NULL, body TEXT NOT NULL)")
        db.execute("CREATE TABLE IF NOT EXISTS effects (key TEXT PRIMARY KEY, body TEXT NOT NULL)")
        db.execute("BEGIN IMMEDIATE")
        yield db
        db.commit()
    except BaseException:
        db.rollback()
        raise
    finally:
        db.close()


def encode(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def decode(body):
    data = json.loads(body)
    data["steps"] = [Step(**item) for item in data["steps"]]
    return Run(**data)


def put(db, run):
    db.execute("INSERT INTO runs VALUES (?, ?, ?) ON CONFLICT(id) DO UPDATE SET status=excluded.status, body=excluded.body",
               (run.run_id, run.status, encode(asdict(run))))


def get(db, run_id):
    row = db.execute("SELECT body FROM runs WHERE id=?", (run_id,)).fetchone()
    if row is None:
        raise KeyError(run_id)
    return decode(row[0])


def save(run):
    with transaction() as db:
        put(db, run)


def load(run_id):
    with transaction() as db:
        return get(db, run_id)


def list_runs(status=None):
    with transaction() as db:
        query = "SELECT body FROM runs"
        params = ()
        if status is not None:
            query += " WHERE status=?"
            params = (status,)
        return [decode(row[0]) for row in db.execute(query + " ORDER BY rowid DESC", params)]


def get_effect(db, key):
    row = db.execute("SELECT body FROM effects WHERE key=?", (key,)).fetchone()
    return json.loads(row[0]) if row else None


def record_effect(db, key, value):
    db.execute("INSERT INTO effects VALUES (?,?)", (key, encode(value)))


def effects(db):
    return [json.loads(row[0]) for row in db.execute("SELECT body FROM effects ORDER BY rowid")]
