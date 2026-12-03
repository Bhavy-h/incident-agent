"""Pseudonymise personal / network identifiers before any text leaves the process.

Design:
  * Redaction happens once, at index time. Everything downstream (tools, the
    model, run logs, reports) only ever sees redacted text.
  * Tokens are keyed HMAC-SHA256(secret_salt, kind|value), truncated. This makes
    them (a) deterministic regardless of the order files are indexed in parallel,
    (b) stable across runs so two run logs can be compared, and (c) not
    reversible by brute force (IPv4 space is tiny; a plain hash would not be).
  * The salt lives in a local file that is git-ignored and never logged.
  * The token -> original mapping is kept in memory only, so the local CLI can
    optionally `--reveal` originals in the terminal. It is never written to disk.
"""

from __future__ import annotations

import hashlib
import hmac
import os
import re
import secrets
import threading
from pathlib import Path

# Accounts that identify a system role, not a person. Kept readable because they
# carry diagnostic meaning ("root login failed" vs "<USER> login failed").
SYSTEM_ACCOUNTS = {"root", "unknown", "nobody", "daemon", "admin", "administrator", "guest",
                   "test", "user", "ftp", "www-data", "mysql", "postgres", "oracle", "yarn",
                   "hdfs", "cyrus", "news", "mail", "system", "local"}

_TLDS = r"(?:com|net|org|edu|gov|mil|io|co|info|biz|cn|ru|de|uk|jp|hk|in|br|fr|kr|tw|nl|eu|us)"

_EMAIL = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_IPV4 = re.compile(r"(?<![\d.])(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)(?![\d.])")
_MAC = re.compile(r"\b(?:[0-9A-Fa-f]{2}:){5}[0-9A-Fa-f]{2}\b")
# Lookahead stops Java packages ("java.io.IOException") being treated as hostnames.
_DOMAIN = re.compile(r"\b(?:[A-Za-z0-9-]+\.)+" + _TLDS + r"\b(?!\.[A-Za-z0-9])", re.IGNORECASE)
# (pattern, group index, kind). Applied after IPs are tokenised.
_CONTEXTUAL = [
    # user@host with no TLD (e.g. Hadoop "LeaseRenewer:alice@node-41"). Host must start with a
    # letter so Java "Class@774" identity hashes are left alone.
    (re.compile(r"\b([A-Za-z][\w.-]*)@[A-Za-z][\w-]*"), 1, "USER"),
    (re.compile(r"\binvalid user ([^\s\[\]<>]+)", re.IGNORECASE), 1, "USER"),
    (re.compile(r"\b(?:for|by) ([A-Za-z0-9._-]+) from <IP_"), 1, "USER"),
    (re.compile(r"\buser[= ]([A-Za-z0-9._-]+)", re.IGNORECASE), 1, "USER"),
    (re.compile(r"\b(?:ruser|logname|USER|acct)=([^\s;,]+)"), 1, "USER"),
    (re.compile(r"[\\/](?:Users|home)[\\/]([^\\/\s]+)"), 1, "USER"),
    (re.compile(r"\brhost=([^\s<]\S*)"), 1, "HOST"),
    # syslog header "Mon dd hh:mm:ss HOSTNAME process[pid]:"
    (re.compile(r"^(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\s+\d{1,2} \d{2}:\d{2}:\d{2} (\S+) "), 1, "HOST"),
]

_TOKEN = re.compile(r"<(?:IP|EMAIL|MAC|HOST|USER)_[0-9a-f]{8}>")


def load_salt(path: Path) -> bytes:
    """Read or create the local secret salt (0600)."""
    if path.exists():
        return bytes.fromhex(path.read_text().strip())
    path.parent.mkdir(parents=True, exist_ok=True)
    salt = secrets.token_bytes(32)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w") as f:
        f.write(salt.hex())
    return salt


class Redactor:
    def __init__(self, salt: bytes):
        self._salt = salt
        self._reverse: dict[str, str] = {}
        self._lock = threading.Lock()  # index files are redacted from several threads
        self.counts: dict[str, int] = {}

    def _token(self, kind: str, value: str) -> str:
        digest = hmac.new(self._salt, f"{kind}|{value}".encode(), hashlib.sha256).hexdigest()[:8]
        tok = f"<{kind}_{digest}>"
        with self._lock:
            self._reverse.setdefault(tok, value)
            self.counts[kind] = self.counts.get(kind, 0) + 1
        return tok

    def _sub_all(self, rx: re.Pattern, kind: str, text: str) -> str:
        return rx.sub(lambda m: self._token(kind, m.group(0)), text)

    def _sub_group(self, rx: re.Pattern, group: int, kind: str, text: str) -> str:
        def repl(m: re.Match) -> str:
            value = m.group(group)
            if not value or _TOKEN.fullmatch(value) or value.startswith("<"):
                return m.group(0)
            if kind == "USER" and (value.lower() in SYSTEM_ACCOUNTS or value.isdigit()):
                return m.group(0)
            s, e = m.span(group)
            base = m.start(0)
            whole = m.group(0)
            return whole[: s - base] + self._token(kind, value) + whole[e - base:]
        return rx.sub(repl, text)

    def redact(self, text: str) -> str:
        text = self._sub_all(_EMAIL, "EMAIL", text)
        text = self._sub_all(_IPV4, "IP", text)
        text = self._sub_all(_MAC, "MAC", text)
        for rx, group, kind in _CONTEXTUAL:
            text = self._sub_group(rx, group, kind, text)
        text = self._sub_all(_DOMAIN, "HOST", text)
        return text

    def reveal(self, text: str) -> str:
        """Local display only. Never call this on anything that is logged or sent to a model."""
        return _TOKEN.sub(lambda m: self._reverse.get(m.group(0), m.group(0)), text)
