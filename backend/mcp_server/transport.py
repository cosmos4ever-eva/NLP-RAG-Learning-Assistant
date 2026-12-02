"""Secure transport configuration shared by MCP entrypoints."""

import os

from mcp.server.transport_security import TransportSecuritySettings


def _csv_env(name: str, fallback: list[str]) -> list[str]:
    raw = os.getenv(name, "")
    values = [item.strip() for item in raw.split(",") if item.strip()]
    return values or fallback


def transport_security_from_env() -> TransportSecuritySettings:
    """Require an explicit public host/origin allowlist for remote deployment."""

    return TransportSecuritySettings(
        enable_dns_rebinding_protection=True,
        allowed_hosts=_csv_env(
            "MCP_ALLOWED_HOSTS",
            ["127.0.0.1:*", "localhost:*", "[::1]:*"],
        ),
        allowed_origins=_csv_env(
            "MCP_ALLOWED_ORIGINS",
            [
                "http://127.0.0.1:*",
                "http://localhost:*",
                "http://[::1]:*",
            ],
        ),
    )
