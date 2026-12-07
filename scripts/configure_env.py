"""Create the root .env securely without displaying credential values."""

from __future__ import annotations

import argparse
import getpass
import os
import re
import secrets
import subprocess
import sys
import tempfile
from pathlib import Path

from dotenv import dotenv_values

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ENV_PATH = PROJECT_ROOT / ".env"
PLACEHOLDERS = {
    "",
    "your_groq_api_key_here",
    "your_gemini_api_key_here",
    "your_neo4j_password_here",
    "your_password",
}
DEFAULTS = {
    "PRIMARY_PROVIDER": "groq",
    "PRIMARY_MODEL": "openai/gpt-oss-20b",
    "FALLBACK_PROVIDER": "gemini",
    "FALLBACK_MODEL": "gemini-3.5-flash-lite",
    "GOOGLE_GENAI_USE_VERTEXAI": "false",
    "GOOGLE_CLOUD_PROJECT": "",
    "NEO4J_URI": "bolt://localhost:7687",
    "NEO4J_USER": "neo4j",
}


def _configured(value: str | None) -> bool:
    return bool(value and value.strip() and value.strip().lower() not in PLACEHOLDERS)


def _read_values(text: str) -> dict[str, str | None]:
    from io import StringIO

    return dict(dotenv_values(stream=StringIO(text)))


def _encode_value(value: str) -> str:
    if re.fullmatch(r"[A-Za-z0-9_./:+-]*", value):
        return value
    escaped = value.replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'


def _set_line(lines: list[str], key: str, value: str) -> None:
    pattern = re.compile(rf"^\s*(?:export\s+)?{re.escape(key)}\s*=")
    replacement = f"{key}={_encode_value(value)}"
    matching = [index for index, line in enumerate(lines) if pattern.match(line)]
    if matching:
        first = matching[0]
        lines[first] = replacement
        for index in reversed(matching[1:]):
            del lines[index]
    else:
        lines.append(replacement)


def _docker_database_state() -> bool | None:
    """True if this project's container/volume exists, False if Docker confirms none."""
    try:
        containers = subprocess.run(
            ["docker", "ps", "-a", "--format", "{{.Names}}"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        volumes = subprocess.run(
            ["docker", "volume", "ls", "--format", "{{.Name}}"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if containers.returncode or volumes.returncode:
        return None
    container_names = set(containers.stdout.splitlines())
    volume_names = set(volumes.stdout.splitlines())
    return "diabetes-neo4j" in container_names or "diabetes_neo4j_data" in volume_names


def _prompt_secret(label: str, non_interactive: bool) -> str:
    if non_interactive or not (sys.stdin.isatty() and sys.stderr.isatty()):
        return ""
    try:
        return getpass.getpass(f"{label} (press Enter to leave unset): ").strip()
    except (EOFError, KeyboardInterrupt):
        print("Input cancelled; the value will remain unset.")
        return ""


def _secure_acl(path: Path) -> bool:
    """Restrict .env access to the current user without blocking future updates.

    Windows MODIFY (M) includes the DELETE right required by os.replace() when
    replacing an existing .env file. Granting only (R,W) can make a file appear
    writable while still preventing atomic replacement on a later run.
    """
    if os.name != "nt":
        try:
            os.chmod(path, 0o600)
            return True
        except OSError:
            return False

    try:
        identity = subprocess.run(
            ["whoami"], capture_output=True, text=True, timeout=10, check=True
        ).stdout.strip()
        if not identity:
            return False
        result = subprocess.run(
            ["icacls", str(path), "/inheritance:r", "/grant:r", f"{identity}:(M)"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        return result.returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def _write_env(lines: list[str]) -> None:
    """Write .env atomically and report the failing operation without secrets."""
    content = "\n".join(lines).rstrip() + "\n"
    stage = "creating temporary file"
    temporary_path: Path | None = None
    fd: int | None = None
    try:
        # Repair the ACL on an existing file first. The previous (R,W) ACL did
        # not necessarily include DELETE, which Windows needs for os.replace().
        if os.name == "nt" and ENV_PATH.exists():
            stage = "updating permissions on the existing .env file"
            if not _secure_acl(ENV_PATH):
                # Do not fail solely because ACL tightening is unavailable; the
                # actual replace below will provide the definitive permission check.
                pass

        stage = "creating temporary file"
        fd, temporary_name = tempfile.mkstemp(
            prefix=".env.", suffix=".tmp", dir=PROJECT_ROOT
        )
        temporary_path = Path(temporary_name)

        stage = "writing temporary file"
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            fd = None  # fdopen now owns and closes the descriptor.
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())

        stage = "replacing the root .env file"
        os.replace(temporary_path, ENV_PATH)
        temporary_path = None

        stage = "setting .env permissions"
        if not _secure_acl(ENV_PATH):
            print(
                "Warning: .env was written, but Windows permissions could not "
                "be restricted automatically. Check the file's Security settings."
            )
    except OSError as exc:
        winerror = getattr(exc, "winerror", None)
        detail = f"{type(exc).__name__}; errno={exc.errno}"
        if winerror is not None:
            detail += f"; winerror={winerror}"
        raise OSError(f"{stage} failed ({detail}).") from None
    finally:
        if fd is not None:
            try:
                os.close(fd)
            except OSError:
                pass
        if temporary_path is not None and temporary_path.exists():
            try:
                temporary_path.unlink()
            except OSError:
                # Preserve the primary error; the temporary file contains the
                # same local configuration data and is not printed or logged.
                pass


def configure(non_interactive: bool = False) -> int:
    try:
        original = ENV_PATH.read_text(encoding="utf-8-sig") if ENV_PATH.exists() else ""
    except OSError:
        print("Could not read the root .env file. No credentials were changed.")
        return 1

    lines = original.splitlines()
    values = _read_values(original)
    for key, default in DEFAULTS.items():
        if not _configured(values.get(key)):
            _set_line(lines, key, default)

    groq_key = values.get("GROQ_API_KEY")
    if not _configured(groq_key):
        groq_key = _prompt_secret("Groq API key (GROQ_API_KEY)", non_interactive)
        _set_line(lines, "GROQ_API_KEY", groq_key)

    gemini_key = values.get("GOOGLE_API_KEY") or values.get("GEMINI_API_KEY")
    if not _configured(gemini_key):
        gemini_key = _prompt_secret(
            "Google Gemini API key (GOOGLE_API_KEY; GEMINI_API_KEY is also supported)",
            non_interactive,
        )
        _set_line(lines, "GOOGLE_API_KEY", gemini_key)

    neo4j_password = values.get("NEO4J_PASSWORD")
    password_generated = False
    if not _configured(neo4j_password):
        database_state = _docker_database_state()
        if database_state is False:
            neo4j_password = secrets.token_hex(32)
            password_generated = True
        else:
            # Existing or unknown storage must keep its existing credentials.
            neo4j_password = _prompt_secret(
                "Existing Neo4j password (NEO4J_PASSWORD)", non_interactive
            )
        _set_line(lines, "NEO4J_PASSWORD", neo4j_password or "")

    try:
        _write_env(lines)
    except OSError as exc:
        # This diagnostic contains only the failed operation and OS error
        # metadata; it never includes the .env contents or entered secrets.
        print(f"Could not safely write the root .env file: {exc}")
        print("No credential values were displayed. Check the .env file lock and Windows Security permissions.")
        return 1

    final_values = _read_values(ENV_PATH.read_text(encoding="utf-8"))
    groq_configured = _configured(final_values.get("GROQ_API_KEY"))
    gemini_configured = _configured(
        final_values.get("GOOGLE_API_KEY") or final_values.get("GEMINI_API_KEY")
    )
    neo4j_configured = _configured(final_values.get("NEO4J_PASSWORD"))

    print(f"Environment file ready: {ENV_PATH}")
    print(f"Groq API key: {'configured' if groq_configured else 'unset'}")
    print(f"Gemini API key: {'configured' if gemini_configured else 'unset'}")
    if password_generated:
        print("Generated a new Neo4j password and saved it in .env; its value was not displayed.")
    print(f"Neo4j password: {'configured' if neo4j_configured else 'unset'}")
    if not groq_configured or not gemini_configured:
        missing = []
        if not groq_configured:
            missing.append("Groq")
        if not gemini_configured:
            missing.append("Gemini")
        print(f"Live provider tests are blocked until these local keys are configured: {', '.join(missing)}.")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--non-interactive",
        action="store_true",
        help="Leave missing API keys unset; generate a Neo4j password only if Docker confirms no project database exists.",
    )
    args = parser.parse_args()
    return configure(non_interactive=args.non_interactive)


if __name__ == "__main__":
    raise SystemExit(main())
