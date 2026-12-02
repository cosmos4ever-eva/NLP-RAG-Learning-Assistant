"""Run the public course MCP server over Streamable HTTP."""

import os

from .server import build_mcp_server
from .transport import transport_security_from_env


if __name__ == "__main__":
    build_mcp_server().run(
        transport="streamable-http",
        host=os.getenv("MCP_HOST", "127.0.0.1"),
        port=int(os.getenv("MCP_PORT", "8001")),
        streamable_http_path="/mcp",
        stateless_http=True,
        json_response=True,
        transport_security=transport_security_from_env(),
    )
