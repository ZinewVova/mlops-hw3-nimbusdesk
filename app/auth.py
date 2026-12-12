"""Resolve the local fixture users from server-configured bearer tokens."""
import json
import os
from dataclasses import dataclass
from pathlib import Path
from secrets import compare_digest

from fastapi import Depends, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

bearer = HTTPBearer(auto_error=False)
FIXTURES = Path(__file__).resolve().parents[1] / "data" / "service_state.json"


@dataclass(frozen=True)
class Identity:
    user_id: str
    tenant_id: str
    role: str


IDENTITIES = tuple(Identity(**row) for row in json.loads(FIXTURES.read_text())["identities"])


def optional_identity(
    credentials: HTTPAuthorizationCredentials | None = Depends(bearer),
) -> Identity | None:
    if credentials is None:
        return None
    matches = [
        identity for identity in IDENTITIES
        if (token := os.getenv(f"NIMBUS_TOKEN_{identity.user_id.upper()}"))
        and compare_digest(credentials.credentials.encode(), token.encode())
    ]
    if len(matches) != 1:
        raise HTTPException(401, "Invalid bearer token", headers={"WWW-Authenticate": "Bearer"})
    return matches[0]


def require_identity(identity: Identity | None = Depends(optional_identity)) -> Identity:
    if identity is None:
        raise HTTPException(401, "Bearer token required", headers={"WWW-Authenticate": "Bearer"})
    return identity
