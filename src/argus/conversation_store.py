"""Transactional, local chat history and evidence. The research corpus is read separately."""
import hashlib
import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from argus.ingestion import MAX_BYTES, DocumentInput, parse_document

DEFAULT_CHAT_DB = Path("artifacts/conversations/chat.sqlite3")

SCHEMA = """
CREATE TABLE IF NOT EXISTS chats (
    id TEXT PRIMARY KEY, title TEXT NOT NULL, created TEXT NOT NULL, updated TEXT NOT NULL,
    archived INTEGER NOT NULL DEFAULT 0, named INTEGER NOT NULL DEFAULT 0,
    memory TEXT NOT NULL DEFAULT ''
);
CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY, chat TEXT NOT NULL REFERENCES chats ON DELETE CASCADE,
    role TEXT NOT NULL CHECK(role IN ('user','assistant')), text TEXT NOT NULL, data TEXT NOT NULL,
    created TEXT NOT NULL, reply_to INTEGER REFERENCES messages ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS messages_chat ON messages(chat,id);
CREATE TABLE IF NOT EXISTS attachments (
    chat TEXT NOT NULL REFERENCES chats ON DELETE CASCADE, hash TEXT NOT NULL,
    name TEXT NOT NULL, format TEXT NOT NULL, bytes BLOB NOT NULL, spans TEXT NOT NULL,
    PRIMARY KEY (chat,hash)
);
CREATE TABLE IF NOT EXISTS citations (
    chat TEXT NOT NULL REFERENCES chats ON DELETE CASCADE, number INTEGER NOT NULL,
    identity TEXT NOT NULL, data TEXT NOT NULL, PRIMARY KEY (chat,number), UNIQUE(chat,identity)
);
"""


def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def encode(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True)


def parse_attachment(name, data):
    if not 0 < len(data) <= MAX_BYTES:
        raise ValueError("Each attachment must be between 1 byte and 32 MiB")
    name = Path(name.replace(chr(92), "/")).name[:200]
    fmt = Path(name).suffix.lower().removeprefix(".")
    fmt = "html" if fmt == "htm" else fmt
    if fmt not in {"pdf", "html", "csv"}:
        raise ValueError("Attach a text-bearing PDF, HTML or UTF-8 CSV")
    digest = hashlib.sha256(data).hexdigest()
    # Parsing consumes only format and parser options. Temporary sources have no
    # asserted publication date or URL. They never enter DocumentInput storage.
    entry = DocumentInput.model_construct(format=fmt, document_id=f"attachment-{digest[:24]}")
    if fmt == "pdf" and not data.startswith(b"%PDF-"):
        raise ValueError("The PDF header is missing")
    try:
        spans = parse_document(entry, data)
    except Exception as exc:
        raise ValueError(f"Unable to parse the {fmt.upper()} attachment") from exc
    if sum(len(span.text) for span in spans) > MAX_BYTES:
        raise ValueError("The parsed attachment exceeds the local text limit")
    return {"hash": digest, "name": name, "format": fmt, "bytes": data,
            "spans": [{"anchor": span.anchor, "text": span.text} for span in spans]}


class ConversationStore:
    def __init__(self, path=DEFAULT_CHAT_DB):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.touch(mode=0o600, exist_ok=True)
        with self.connect() as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.executescript(SCHEMA)

    @contextmanager
    def connect(self):
        conn = sqlite3.connect(self.path, timeout=5)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys=ON")
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def create(self):
        key = uuid4().hex
        now = utc_now()
        with self.connect() as conn:
            conn.execute("INSERT INTO chats(id,title,created,updated) VALUES (?,?,?,?)",
                         (key, "New conversation", now, now))
        return key

    def get(self, chat):
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM chats WHERE id=?", (chat,)).fetchone()
        return dict(row) if row else None

    def list(self, search="", *, archived=False):
        pattern = "%" + search.casefold().replace("!", "!!").replace("%", "!%").replace("_", "!_") + "%"
        with self.connect() as conn:
            return [dict(row) for row in conn.execute("""
                SELECT id,title,updated FROM chats
                WHERE archived=? AND (lower(title) LIKE ? ESCAPE '!' OR EXISTS (
                    SELECT 1 FROM messages WHERE chat=chats.id AND lower(text) LIKE ? ESCAPE '!'
                )) ORDER BY updated DESC,rowid DESC LIMIT 100
            """, (int(archived), pattern, pattern))]

    def rename(self, chat, title, *, automatic=False):
        title = " ".join(title.split())[:72]
        if title:
            with self.connect() as conn:
                if automatic:
                    conn.execute("UPDATE chats SET title=?,named=1 WHERE id=? AND named=0", (title, chat))
                else:
                    conn.execute("UPDATE chats SET title=?,named=1 WHERE id=?", (title, chat))

    def archive(self, chat, value=True):
        with self.connect() as conn:
            conn.execute("UPDATE chats SET archived=? WHERE id=?", (int(value), chat))

    def delete(self, chat):
        with self.connect() as conn:
            conn.execute("DELETE FROM chats WHERE id=?", (chat,))

    def messages(self, chat, *, limit=None, before=None):
        with self.connect() as conn:
            rows = conn.execute("""
                SELECT * FROM messages WHERE chat=? AND (? IS NULL OR id<?)
                ORDER BY id DESC LIMIT ?
            """, (chat, before, before, -1 if limit is None else limit)).fetchall()
        return [{**dict(row), "data": json.loads(row["data"])} for row in reversed(rows)]

    def add_user(self, chat, text, settings, attachments=()):
        with self.connect() as conn:
            for a in attachments:
                conn.execute("INSERT OR IGNORE INTO attachments VALUES (?,?,?,?,?,?)",
                             (chat, a["hash"], a["name"], a["format"], a["bytes"], encode(a["spans"])))
            return self._append(conn, chat, "user", text, {**settings,
                                "attachments": [a["hash"] for a in attachments]})

    def add_reply(self, chat, user_id, text, data):
        with self.connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            last = conn.execute("""
                SELECT id FROM messages WHERE chat=? AND role='user' ORDER BY id DESC LIMIT 1
            """, (chat,)).fetchone()
            if last is None or last["id"] != user_id:
                raise ValueError("A newer turn exists. Reopen this conversation.")
            conn.execute("DELETE FROM messages WHERE chat=? AND reply_to=?", (chat, user_id))
            reply = self._append(conn, chat, "assistant", text, data, user_id)
            if data.get("memory"):
                conn.execute("UPDATE chats SET memory=? WHERE id=?", (data["memory"], chat))
            if data.get("title"):
                conn.execute("UPDATE chats SET title=?,named=1 WHERE id=? AND named=0",
                             (data["title"], chat))
            return reply

    @staticmethod
    def _append(conn, chat, role, text, data, reply_to=None):
        now = utc_now()
        result = conn.execute(
            "INSERT INTO messages(chat,role,text,data,created,reply_to) VALUES (?,?,?,?,?,?)",
            (chat, role, text, encode(data), now, reply_to))
        conn.execute("UPDATE chats SET updated=? WHERE id=?", (now, chat))
        return result.lastrowid

    def attachments(self, chat):
        with self.connect() as conn:
            return [dict(row) for row in conn.execute("""
                SELECT hash,name,format,json_array_length(spans) AS segments FROM attachments WHERE chat=? ORDER BY rowid DESC
            """, (chat,))]

    def attachment(self, chat, digest, *, raw=False):
        columns = "hash,name,format,spans,bytes" if raw else "hash,name,format,spans"
        with self.connect() as conn:
            row = conn.execute(f"SELECT {columns} FROM attachments WHERE chat=? AND hash=?",
                               (chat, digest)).fetchone()
        return {**dict(row), "spans": json.loads(row["spans"])} if row else None

    def register(self, chat, source):
        identity = hashlib.sha256(encode({k: source.get(k) for k in (
            "origin", "sha256", "evidence_id", "anchor", "span_start", "span_end", "source_url",
            "publication_date", "title", "issuer", "text",
        )}).encode()).hexdigest()
        with self.connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute("SELECT number FROM citations WHERE chat=? AND identity=?",
                               (chat, identity)).fetchone()
            if row:
                return row["number"]
            number = conn.execute("SELECT COALESCE(MAX(number),0)+1 FROM citations WHERE chat=?",
                                  (chat,)).fetchone()[0]
            conn.execute("INSERT INTO citations VALUES (?,?,?,?)", (chat, number, identity, encode(source)))
            return number

    def source(self, chat, number):
        with self.connect() as conn:
            row = conn.execute("SELECT data FROM citations WHERE chat=? AND number=?", (chat, number)).fetchone()
        return json.loads(row["data"]) if row else None
