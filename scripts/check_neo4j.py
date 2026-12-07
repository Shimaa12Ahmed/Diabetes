"""Check Neo4j connectivity without showing credentials or connection details."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from neo4j import GraphDatabase
from neo4j.exceptions import AuthError, ServiceUnavailable

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")
load_dotenv(PROJECT_ROOT / "Neo4j" / ".env")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quiet", action="store_true", help="Only return an exit status.")
    args = parser.parse_args()

    uri = (os.getenv("NEO4J_URI") or "bolt://localhost:7687").strip()
    username = (os.getenv("NEO4J_USER") or "neo4j").strip()
    password = (os.getenv("NEO4J_PASSWORD") or "").strip()
    if not password:
        if not args.quiet:
            print("Neo4j is not configured: NEO4J_PASSWORD is unset.")
        return 2

    driver = None
    try:
        driver = GraphDatabase.driver(
            uri,
            auth=(username, password),
            connection_timeout=3,
            max_connection_lifetime=60,
        )
        driver.verify_connectivity()
        with driver.session() as session:
            result = session.run("RETURN 1 AS ready").single()
            if result is None or result["ready"] != 1:
                raise RuntimeError("Neo4j readiness query returned no result")
    except AuthError:
        if not args.quiet:
            print("Neo4j rejected the configured credentials. Check NEO4J_USER and NEO4J_PASSWORD.")
        return 3
    except ServiceUnavailable:
        if not args.quiet:
            print("Neo4j is not reachable. Start the database and check NEO4J_URI.")
        return 4
    except Exception as exc:
        if not args.quiet:
            print(f"Neo4j connectivity check failed ({type(exc).__name__}).")
        return 5
    finally:
        if driver is not None:
            driver.close()

    if not args.quiet:
        print("Neo4j connectivity: OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
