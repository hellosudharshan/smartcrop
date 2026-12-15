"""User accounts in SQLite with salted PBKDF2 password hashes."""

from __future__ import annotations

import hashlib
import hmac
import secrets
import sqlite3
from pathlib import Path

from smartcrop.config import DB_PATH

ALGORITHM = "pbkdf2_sha256"
ITERATIONS = 310_000
MIN_PASSWORD_LENGTH = 8


def hash_password(password: str, *, salt: str | None = None, iterations: int = ITERATIONS) -> str:
    salt = salt or secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode(), salt.encode(), iterations).hex()
    return f"{ALGORITHM}${iterations}${salt}${digest}"


def verify_password(password: str, stored: str) -> bool:
    try:
        algorithm, iterations, salt, _ = stored.split("$")
    except ValueError:
        return False
    if algorithm != ALGORITHM:
        return False
    candidate = hash_password(password, salt=salt, iterations=int(iterations))
    return hmac.compare_digest(candidate, stored)


class UserStore:
    """Small wrapper around the users table."""

    def __init__(self, path: Path | str = DB_PATH):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.execute(
                """CREATE TABLE IF NOT EXISTS users (
                       username      TEXT PRIMARY KEY COLLATE NOCASE,
                       password_hash TEXT NOT NULL,
                       created_at    TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                   )"""
            )

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.path)

    def create_user(self, username: str, password: str) -> None:
        username = username.strip()
        if not username:
            raise ValueError("Username is required.")
        if len(password) < MIN_PASSWORD_LENGTH:
            raise ValueError(f"Password must be at least {MIN_PASSWORD_LENGTH} characters.")
        try:
            with self._connect() as conn:
                conn.execute(
                    "INSERT INTO users (username, password_hash) VALUES (?, ?)",
                    (username, hash_password(password)),
                )
        except sqlite3.IntegrityError as exc:
            raise ValueError("That username is already taken.") from exc

    def authenticate(self, username: str, password: str) -> bool:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT password_hash FROM users WHERE username = ?", (username.strip(),)
            ).fetchone()
        return bool(row) and verify_password(password, row[0])

    def list_users(self) -> list[tuple[str, str]]:
        """Usernames and sign-up times. Never returns hashes."""
        with self._connect() as conn:
            return conn.execute(
                "SELECT username, created_at FROM users ORDER BY created_at"
            ).fetchall()


def check_admin(username: str, password: str, expected_password: str | None) -> bool:
    """Admin login is only enabled when an admin password is configured."""
    if not expected_password:
        return False
    return hmac.compare_digest(username, "admin") and hmac.compare_digest(
        password, expected_password
    )
