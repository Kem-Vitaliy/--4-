"""Ковзне вікно прийнятих замовлень для кожного клієнта."""
from collections import deque
from math import ceil
import os
from pathlib import Path
from time import monotonic

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parents[1] / '.env')

PER_MINUTE = int(os.getenv("RATE_LIMIT_PER_MINUTE", "10"))
if PER_MINUTE <= 0:
    raise ValueError("RATE_LIMIT_PER_MINUTE повинен бути додатним.")
WINDOW = 60
_clients = {}


class RateLimited(Exception):
    def __init__(self, retry_after):
        self.retry_after = retry_after


def acquire(client):
    now = monotonic()
    for key in list(_clients):
        queue = _clients[key]
        while queue and queue[0] <= now - WINDOW:
            queue.popleft()
        if not queue:
            del _clients[key]
    queue = _clients.setdefault(client, deque())
    if len(queue) >= PER_MINUTE:
        raise RateLimited(max(1, ceil(WINDOW - (now - queue[0]))))
    queue.append(now)


def settings():
    return {"per_minute": PER_MINUTE, "window_seconds": WINDOW}
