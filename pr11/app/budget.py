"""Атомарне резервування денного бюджету між запитами."""
from contextlib import closing, contextmanager
from datetime import datetime, timedelta, timezone
import os
from pathlib import Path
import sqlite3
from uuid import uuid4

from .costs import to_units, usd
from .providers.base import ProviderError


@contextmanager
def database():
    path = Path(os.getenv("BUDGET_FILE", "state/budget.sqlite3"))
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path, timeout=5)) as db, db:
        db.execute("CREATE TABLE IF NOT EXISTS charges (id TEXT PRIMARY KEY, day TEXT, units INTEGER, held INTEGER)")
        db.execute("BEGIN IMMEDIATE")
        yield db


def day():
    return datetime.now(timezone.utc).date()


def limit():
    return to_units(os.getenv("BUDGET_DAILY_USD", "1.00"))


def balances(db, today):
    return db.execute(
        "SELECT COALESCE(SUM(CASE WHEN held=0 THEN units ELSE 0 END),0),"
        " COALESCE(SUM(CASE WHEN held=1 THEN units ELSE 0 END),0) FROM charges WHERE day=?",
        (today.isoformat(),),
    ).fetchone()


def status():
    today = day()
    with database() as db:
        spent, held = balances(db, today)
    cap = limit()
    warning = spent + held >= cap * float(os.getenv("BUDGET_WARN_AT", "0.8"))
    reset = datetime.combine(today+timedelta(days=1), datetime.min.time(), tzinfo=timezone.utc)
    return {"date": today.isoformat(), "limit": usd(cap), "spent": usd(spent),
            "reserved": usd(held), "remaining": usd(max(0,cap-spent-held)),
            "warning": warning, "reset_at": reset.isoformat()}


def reserve(units):
    today = day()
    key = uuid4().hex
    with database() as db:
        spent, held = balances(db, today)
        if units > 0 and spent + held + units > limit():
            reset = datetime.combine(today+timedelta(days=1), datetime.min.time(), tzinfo=timezone.utc)
            error = ProviderError("budget", "Недостатньо денного бюджету для нової спроби.")
            error.reset_at = reset.isoformat()
            raise error
        db.execute("INSERT INTO charges VALUES (?,?,?,1)", (key,today.isoformat(),units))
    return key


def settle(key, units):
    with database() as db:
        db.execute("UPDATE charges SET held=0, units=? WHERE id=? AND held=1", (units,key))
