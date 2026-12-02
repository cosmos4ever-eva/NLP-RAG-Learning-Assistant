"""ASGI entrypoint for a separately deployed remote MCP server."""

from .server import build_mcp_server
from .transport import transport_security_from_env


server = build_mcp_server()
app = server.streamable_http_app(
    streamable_http_path="/mcp",
    stateless_http=True,
    json_response=True,
    transport_security=transport_security_from_env(),
    host="0.0.0.0",
)
