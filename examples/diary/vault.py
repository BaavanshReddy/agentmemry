"""
vault.py: an encrypted store for private diary entries.

Each entry (text, date, tags and embedding) is encrypted as one unit before it
touches the disk. The embedding is included because it can reveal a good deal
about the text it came from. Search therefore happens in memory, after unlock.

The key comes from the passphrase through scrypt and is never stored. There is
no recovery: a forgotten passphrase means the entries are gone.

Still visible to someone who has the file: that it is a vault, how many entries
it holds, their order, and roughly how long each one is.
"""

import base64
import json
import os
import sqlite3
import time
import uuid

from agentmemry.embeddings import embed, to_bytes
from agentmemry.fields import to_timestamp
from agentmemry.retrieval import search

try:
    from cryptography.fernet import Fernet, InvalidToken
    from cryptography.hazmat.primitives.kdf.scrypt import Scrypt
except ImportError as error:
    raise ImportError(
        'The diary vault needs the cryptography package: pip install "agentmemry[diary]"'
    ) from error

SCRYPT_N = 2**17  # about 128 MB of memory and a fraction of a second per guess
CHECK = b"agentmemry-diary-vault"


class WrongPassphrase(ValueError):
    """The passphrase does not open this vault."""


def _derive_key(passphrase: str, salt: bytes, n: int) -> bytes:
    raw = Scrypt(salt=salt, length=32, n=n, r=8, p=1).derive(passphrase.encode("utf-8"))
    return base64.urlsafe_b64encode(raw)


class Vault:
    """
    Opens the vault at `path`, creating it with this passphrase if it is new.
    Raises WrongPassphrase if it exists and the passphrase does not match.
    """

    def __init__(self, path: str, passphrase: str):
        if not passphrase:
            raise ValueError("the passphrase must not be empty")
        self._conn = sqlite3.connect(path)
        os.chmod(path, 0o600)
        self._conn.execute(
            "CREATE TABLE IF NOT EXISTS vault (salt BLOB NOT NULL, n INTEGER NOT NULL, verifier BLOB NOT NULL)"
        )
        self._conn.execute("CREATE TABLE IF NOT EXISTS entries (id TEXT PRIMARY KEY, token BLOB NOT NULL)")
        row = self._conn.execute("SELECT salt, n, verifier FROM vault").fetchone()
        if row is None:
            salt = os.urandom(16)
            self._fernet = Fernet(_derive_key(passphrase, salt, SCRYPT_N))
            self._conn.execute(
                "INSERT INTO vault VALUES (?, ?, ?)", (salt, SCRYPT_N, self._fernet.encrypt(CHECK))
            )
            self._conn.commit()
        else:
            salt, n, verifier = row
            self._fernet = Fernet(_derive_key(passphrase, salt, n))
            try:
                self._fernet.decrypt(verifier)
            except InvalidToken:
                self._conn.close()
                raise WrongPassphrase("that passphrase does not open this vault") from None

    def add(self, content: str, tags=(), created_at=None) -> str:
        entry_id = str(uuid.uuid4())
        entry = {
            "content": content,
            "tags": list(tags),
            "created_at": time.time() if created_at is None else to_timestamp(created_at),
            "embedding": base64.b64encode(to_bytes(embed(content))).decode("ascii"),
        }
        # Fernet records the time of encryption in the clear. Zero hides it.
        token = self._fernet.encrypt_at_time(json.dumps(entry).encode("utf-8"), current_time=0)
        self._conn.execute("INSERT INTO entries VALUES (?, ?)", (entry_id, token))
        self._conn.commit()
        return entry_id

    def get_all(self, since=None, until=None) -> list[dict]:
        """Decrypt and return entries, newest first."""
        since, until = to_timestamp(since), to_timestamp(until)
        entries = []
        for entry_id, token in self._conn.execute("SELECT id, token FROM entries"):
            entry = json.loads(self._fernet.decrypt(token))
            if since is not None and entry["created_at"] < since:
                continue
            if until is not None and entry["created_at"] >= until:
                continue
            entry["embedding"] = base64.b64decode(entry["embedding"])
            entries.append({"id": entry_id, "private": True, **entry})
        return sorted(entries, key=lambda e: e["created_at"], reverse=True)

    def search(self, query: str, top_k=5, threshold=0.15, since=None, until=None) -> list[dict]:
        return search(embed(query), self.get_all(since, until), top_k=top_k, threshold=threshold)

    def delete(self, entry_id: str) -> bool:
        cursor = self._conn.execute("DELETE FROM entries WHERE id=?", (entry_id,))
        self._conn.commit()
        return cursor.rowcount > 0

    def close(self):
        self._conn.close()
