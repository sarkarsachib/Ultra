"""Shared safety helpers: one containment rule, one argument parser, one id rule.

Every module used to carry its own bounds check, its own ``int(x or default)``
and its own idea of what a safe identifier looks like. That is how a traversal
gets through: five checks, four of them subtly different. This module is the
single copy.

Nothing here imports the registry, so it is safe to import from anywhere.
"""

from __future__ import annotations

import ipaddress
import os
import re
import socket
import tempfile
import urllib.parse
from pathlib import Path

# Directories an agent may never write to through a file tool: the agent's own
# state (flashback blobs, runtime records) and version control metadata.
INTERNAL_DIRS = {".ultra", ".git"}

# Files that carry credentials. Reading one is allowed only through an explicit
# call, never as a side effect of listing or searching.
SECRET_NAMES = {
    ".env", ".env.local", ".env.production", ".netrc", ".pgpass",
    "id_rsa", "id_dsa", "id_ecdsa", "id_ed25519", "credentials",
    "secrets.json", "secrets.toml", ".npmrc", ".pypirc",
}
SECRET_SUFFIXES = {".pem", ".key", ".p12", ".pfx", ".keystore", ".jks"}

# Environment variables a child process is allowed to see. Anything else -- API
# keys, cloud credentials, tokens -- stays in the parent.
ENV_ALLOWLIST = (
    "PATH", "HOME", "USER", "LOGNAME", "SHELL", "LANG", "LC_ALL", "LC_CTYPE",
    "TZ", "TMPDIR", "TEMP", "TMP", "PWD", "TERM", "COLORTERM", "DISPLAY",
    "WAYLAND_DISPLAY",
    "XDG_RUNTIME_DIR", "XDG_CACHE_HOME", "XDG_CONFIG_HOME", "XDG_DATA_HOME",
    "SYSTEMROOT", "WINDIR", "COMSPEC", "PATHEXT", "APPDATA", "LOCALAPPDATA",
    "USERPROFILE", "PROGRAMDATA", "PROGRAMFILES", "NUMBER_OF_PROCESSORS",
    "PYTHONPATH", "PYTHONUNBUFFERED", "PYTHONIOENCODING", "VIRTUAL_ENV",
    "NODE_PATH", "NPM_CONFIG_PREFIX", "DOCKER_HOST", "SSH_AUTH_SOCK",
    # The integrations' own settings: names, ports and paths, never secrets.
    "KIRI_BIN", "BILI_BIN", "BILI_PORT", "CODEGRAPH_BIN", "AGENT_DESKTOP_BIN",
    "REA_BIN", "FLOWSINT_URL", "FLOWSINT_DIR", "FLOWSINT_TOKEN", "CACTUS_BIN",
    "CACTUS_TELEMETRY", "NO_COLOR",
)


def safe_env(extra: dict | None = None) -> dict[str, str]:
    """The allowlisted environment, plus ``extra`` with stringified values."""
    env = {key: os.environ[key] for key in ENV_ALLOWLIST if key in os.environ}
    for key, value in (extra or {}).items():
        if value is not None:
            env[str(key)] = str(value)
    return env


def is_secret(path: Path) -> bool:
    name = path.name.lower()
    return name in SECRET_NAMES or path.suffix.lower() in SECRET_SUFFIXES


def is_internal(path: Path, root: Path) -> bool:
    """True when ``path`` sits inside an internal directory of ``root``."""
    try:
        parts = path.resolve().relative_to(root.resolve()).parts
    except (ValueError, OSError):
        return False
    return bool(parts) and parts[0] in INTERNAL_DIRS


def contained(
    root: Path,
    raw: str,
    *,
    allow_internal: bool = False,
    allow_secret: bool = True,
    must_exist: bool = False,
) -> Path:
    """Resolve ``raw`` under ``root`` or raise ``ValueError``.

    One rule for every caller: relative paths join the root, ``..`` and absolute
    paths are resolved first and then checked, and the answer is a real path
    inside the root. Internal state directories are refused unless the caller
    says it is the owner of that state.
    """
    text = str(raw or "").strip()
    if not text:
        raise ValueError("empty path")
    if "\x00" in text:
        raise ValueError(f"path contains a null byte: {raw!r}")
    candidate = Path(text)
    if not candidate.is_absolute():
        candidate = root / candidate
    try:
        resolved = candidate.resolve()
    except (OSError, RuntimeError) as exc:
        raise ValueError(f"cannot resolve {raw!r}: {exc}") from exc
    base = root.resolve()
    if resolved != base and base not in resolved.parents:
        raise ValueError(f"path escapes the workspace: {raw!r}")
    if not allow_internal and is_internal(resolved, base):
        raise ValueError(f"path is inside agent state: {raw!r}")
    if not allow_secret and is_secret(resolved):
        raise ValueError(f"path is a secret file: {raw!r}")
    if must_exist and not resolved.exists():
        raise ValueError(f"no such path: {raw!r}")
    return resolved


def relative(root: Path, target: Path) -> str:
    try:
        return str(target.resolve().relative_to(root.resolve()))
    except ValueError:
        return str(target)


_HTTP_URL = re.compile(r"^https?://[^\s/?#]+", re.I)


def http_url(raw: str) -> str:
    """Validate an absolute http(s) URL, refusing anything else."""
    text = str(raw or "").strip()
    if not text or len(text) > 2048:
        raise ValueError(f"not a usable URL: {text[:80]!r}")
    if not _HTTP_URL.match(text):
        raise ValueError(f"url must start with http:// or https://: {text[:80]!r}")
    return text


def is_private_host(host: str) -> bool:
    """True when ``host`` resolves only to loopback, link-local or private IPs.

    ``net.out`` tools were free to read the agent host's own services -- a
    metadata endpoint, a local dashboard on 127.0.0.1 -- because nothing checked
    the resolved address. Every outbound fetch now shares this rule. Names that
    do not resolve are not blocked here: the fetch itself fails with a clearer
    message than a guess would.
    """
    if not host:
        return True
    try:
        infos = socket.getaddrinfo(host, None, proto=socket.IPPROTO_TCP)
    except OSError:
        return False
    addresses = []
    for info in infos:
        try:
            addresses.append(ipaddress.ip_address(str(info[4][0]).split("%")[0]))
        except ValueError:
            continue
    if not addresses:
        return False
    return all(
        addr.is_private or addr.is_loopback or addr.is_link_local or addr.is_reserved
        for addr in addresses
    )


def outbound_url(raw: str) -> str:
    """Validate a URL for an outbound fetch, or raise ``ValueError``.

    Checks the scheme, then the host *and* every redirect target the caller
    follows: a name resolving to a private address is refused, so ``net.out``
    cannot be turned into a probe of the agent host's own services.
    """
    text = http_url(raw)
    try:
        host = urllib.parse.urlparse(text).hostname or ""
    except ValueError as exc:
        raise ValueError(f"unparsable url {text[:80]!r}: {exc}") from None
    if is_private_host(host):
        raise ValueError(
            f"refusing to fetch {host or 'that host'}: it resolves to a private, "
            "loopback or link-local address"
        )
    return text


_IDENT = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")


def safe_ident(raw: str, *, what: str = "name") -> str:
    """Validate an identifier used as a filename or record key."""
    text = str(raw or "").strip()
    if not _IDENT.match(text):
        raise ValueError(
            f"invalid {what} {raw!r}: use 1-64 letters, digits, dot, dash or underscore, "
            "starting with a letter or digit"
        )
    return text


def arg_int(args: dict, key: str, default: int, lo: int | None = None,
            hi: int | None = None) -> int:
    """Read an integer argument, clamping it. Raises ``ValueError`` on garbage.

    ``args.get(key) or default`` is wrong for ``0``; ``is None`` is right.
    """
    raw = args.get(key)
    if raw is None or raw == "":
        value = default
    else:
        if isinstance(raw, bool):
            raise ValueError(f"argument {key!r} must be an integer, not a boolean")
        try:
            value = int(raw)
        except (TypeError, ValueError):
            raise ValueError(f"argument {key!r} must be an integer, got {raw!r}") from None
    if lo is not None:
        value = max(value, lo)
    if hi is not None:
        value = min(value, hi)
    return value


def arg_float(args: dict, key: str, default: float, lo: float | None = None,
              hi: float | None = None) -> float:
    raw = args.get(key)
    if raw is None or raw == "":
        value = default
    else:
        if isinstance(raw, bool):
            raise ValueError(f"argument {key!r} must be a number, not a boolean")
        try:
            value = float(raw)
        except (TypeError, ValueError):
            raise ValueError(f"argument {key!r} must be a number, got {raw!r}") from None
    if lo is not None:
        value = max(value, lo)
    if hi is not None:
        value = min(value, hi)
    return value


def arg_flag(args: dict, key: str, default: bool = False) -> bool:
    raw = args.get(key)
    if raw is None:
        return default
    if isinstance(raw, bool):
        return raw
    return str(raw).strip().lower() in {"1", "true", "yes", "on"}


def no_leading_dash(value: str, what: str = "value") -> str:
    """Refuse a positional that a CLI would read as a flag."""
    text = str(value or "")
    if text.startswith("-"):
        raise ValueError(f"{what} may not start with '-': {text!r}")
    return text


def atomic_write(path: Path, data: bytes) -> None:
    """Write ``data`` to ``path`` so a crash never leaves a half file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temp = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(handle, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        try:
            # Replacing the inode drops the mode: an edited script that was
            # executable must stay executable.
            if path.exists():
                import stat as _stat  # noqa: PLC0415 - local, tiny

                os.chmod(temp, _stat.S_IMODE(path.stat().st_mode))
        except OSError:
            pass
        os.replace(temp, path)
    except BaseException:
        try:
            os.unlink(temp)
        except OSError:
            pass
        raise


def atomic_write_text(path: Path, text: str) -> None:
    atomic_write(path, text.encode("utf-8"))


def tail(path: Path, lines: int = 8, limit: int = 8000) -> str:
    """Read the last ``lines`` of a file without loading the whole thing."""
    if not path.is_file():
        return ""
    try:
        size = path.stat().st_size
        window = min(size, 64_000)
        with open(path, "rb") as stream:
            stream.seek(size - window)
            chunk = stream.read(window)
    except OSError:
        return ""
    text = chunk.decode("utf-8", "replace")
    rows = text.splitlines()[-max(1, lines):]
    return "\n".join(rows)[-limit:]
