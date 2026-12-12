import time

import httpx

from app.settings import load_config


def confirm_ticket(client, proposal_id, idempotency_key):
    config = load_config()
    attempts = config["confirmation_attempts"]
    if attempts < 1:
        raise ValueError("Число попыток должно быть положительным")
    deadline = time.monotonic() + config["confirmation_retry_window_seconds"]
    for attempt in range(attempts):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise httpx.TimeoutException("Окно повторов закончилось")
        try:
            response = client.post(
                "/tickets",
                json={"proposal_id": str(proposal_id)},
                headers={"Idempotency-Key": idempotency_key},
                timeout=min(config["tool_timeout_seconds"], remaining),
            )
        except httpx.TransportError:
            if attempt == attempts - 1:
                raise
            delay = config["retry_delay_seconds"]
            if time.monotonic() + delay >= deadline:
                raise
            time.sleep(delay)
            continue

        if response.status_code not in (429, 500, 502, 503, 504) or attempt == attempts - 1:
            return response
        delay = config["retry_delay_seconds"]
        if response.status_code == 429:
            try:
                delay = max(delay, float(response.headers.get("Retry-After", delay)))
            except ValueError:
                pass
        if time.monotonic() + delay >= deadline:
            return response
        time.sleep(delay)
