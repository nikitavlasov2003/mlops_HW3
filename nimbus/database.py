import os

import psycopg
from psycopg.rows import dict_row

from app.settings import load_config


def open_connection():
    config = load_config()
    return psycopg.connect(
        os.environ["DATABASE_URL"],
        connect_timeout=config["database_connect_timeout_seconds"],
        options="-c statement_timeout=" + str(config["database_statement_timeout_ms"]),
        row_factory=dict_row,
    )
