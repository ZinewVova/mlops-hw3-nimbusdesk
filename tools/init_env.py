"""Create a local .env from the example with unique database passwords."""
import os
import secrets
from pathlib import Path

DB_PASSWORDS = {"DB_ADMIN_PASSWORD", "DB_APP_PASSWORD", "DB_DOMAIN_PASSWORD"}
TOKENS = ("NIMBUS_TOKEN_ALICE", "NIMBUS_TOKEN_ANTON", "NIMBUS_TOKEN_BORIS", "NIMBUS_TOKEN_OLGA")
EXAMPLE = Path(__file__).resolve().parents[1] / ".env.example"


def main():
    try:
        fd = os.open(".env", os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError:
        path = Path(".env")
        configured = {line.partition("=")[0] for line in path.read_text().splitlines()}
        missing = [key for key in TOKENS if key not in configured]
        if missing:
            with path.open("a") as stream:
                print("\n# NimbusDesk fixture users", file=stream)
                for key in missing:
                    print(f"{key}={secrets.token_hex(24)}", file=stream)
        return

    with os.fdopen(fd, "w") as stream:
        for line in EXAMPLE.read_text().splitlines():
            key = line.partition("=")[0]
            print(f"{key}={secrets.token_hex(24)}" if key in DB_PASSWORDS or key in TOKENS else line, file=stream)


if __name__ == "__main__":
    main()
