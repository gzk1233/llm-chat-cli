import sqlite3
from pathlib import Path

DB = Path(__file__).parent.parent / "data" / "ragdata.sqlite"

def init_db():
    DB.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB)

    conn.executescript("""
        CREATE TABLE IF NOT EXISTS chunks (
            chunk_id TEXT PRIMARY KEY,
            doc_id TEXT NOT NULL,
            seq INTEGER NOT NULL,
            page INTEGER,
            text TEXT NOT NULL,
            vector BLOB NOT NULL,
            UNIQUE (doc_id, seq)
        );

        CREATE TABLE IF NOT EXISTS documents (
            doc_id TEXT PRIMARY KEY,
            source TEXT NOT NULL,
            sha256 TEXT NOT NULL,
            size INTEGER NOT NULL,
            n_chunks INTEGER NOT NULL,
            n_chars INTEGER NOT NULL
        );
    """)
    conn.commit()

    return conn