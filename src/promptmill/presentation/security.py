"""HTTP hardening for everything PromptMill serves: UI, REST API and docs."""

import base64
import logging
import secrets
from urllib.parse import urlsplit

from starlette.datastructures import Headers, MutableHeaders
from starlette.responses import PlainTextResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

logger = logging.getLogger(__name__)

# Container healthchecks carry no credentials and must always get through.
PUBLIC_PATHS = frozenset({"/health"})

SAFE_METHODS = frozenset({"GET", "HEAD", "OPTIONS"})

# Loopback names cannot be DNS-rebound, so they always pass the host check.
LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})

# The longest valid input is 10,000 characters; the UI has no file uploads.
MAX_BODY_BYTES = 1024 * 1024

RESPONSE_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "SAMEORIGIN",
    "Content-Security-Policy": "frame-ancestors 'self'",
    "Referrer-Policy": "same-origin",
}


def _hostname(netloc: str) -> str | None:
    """Return the lowercase host of a ``host[:port]`` value, None if malformed."""
    try:
        return urlsplit(f"//{netloc}").hostname
    except ValueError:
        return None


def _is_cross_site(headers: Headers) -> bool:
    """Tell whether a browser sent this request on behalf of another site.

    Sec-Fetch-Site is authoritative. Browsers omit it on plain HTTP outside
    localhost, there Origin is compared with the requested host. Non-browser
    clients send neither header and pass.
    """
    fetch_site = headers.get("sec-fetch-site")
    if fetch_site is not None:
        return fetch_site == "cross-site"

    origin = headers.get("origin")
    if origin is None:
        return False
    origin_host = _hostname(origin.partition("://")[2])
    own_hosts = {
        _hostname(headers.get("host", "")),
        _hostname(headers.get("x-forwarded-host", "")),
    }
    return origin_host is None or origin_host not in own_hosts


class SecurityMiddleware:
    """ASGI middleware: host allowlist, cross-site block, body limit, password.

    Pure ASGI on purpose: BaseHTTPMiddleware would sit between the client and
    the streaming responses.
    """

    def __init__(
        self,
        app: ASGIApp,
        password: str | None = None,
        allowed_hosts: tuple[str, ...] = (),
    ) -> None:
        """Initialize the middleware.

        Args:
            app: The wrapped ASGI application.
            password: Shared password, None or empty disables authentication.
            allowed_hosts: Accepted Host names, empty accepts any.
        """
        self._app = app
        self._password = password.encode() if password else None
        self._allowed_hosts = frozenset(allowed_hosts) | LOOPBACK_HOSTS if allowed_hosts else None

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        """Check the request, then pass it on with security headers added."""
        if scope["type"] not in {"http", "websocket"}:
            await self._app(scope, receive, send)
            return

        rejection = self._reject(scope)
        if rejection is not None:
            if scope["type"] == "websocket":
                await send({"type": "websocket.close", "code": 1008})
                return
            for name, value in RESPONSE_HEADERS.items():
                rejection.headers[name] = value
            await rejection(scope, receive, send)
            return

        async def send_with_headers(message: Message) -> None:
            if message["type"] == "http.response.start":
                headers = MutableHeaders(scope=message)
                for name, value in RESPONSE_HEADERS.items():
                    headers.setdefault(name, value)
            await send(message)

        await self._app(scope, receive, send_with_headers)

    def _reject(self, scope: Scope) -> PlainTextResponse | None:
        """Return the error response for a refused request, None to let it pass."""
        if scope["path"] in PUBLIC_PATHS:
            return None

        headers = Headers(scope=scope)

        if (
            self._allowed_hosts is not None
            and _hostname(headers.get("host", "")) not in self._allowed_hosts
        ):
            return PlainTextResponse("Host not allowed", status_code=400)

        # A websocket handshake has no method and no CORS protection.
        method = scope.get("method")
        if method not in SAFE_METHODS and _is_cross_site(headers):
            logger.warning("Blocked cross-site request to %r", scope["path"])
            return PlainTextResponse("Cross-site request blocked", status_code=403)

        if self._password is not None and not self._is_authenticated(headers):
            return PlainTextResponse(
                "Authentication required",
                status_code=401,
                headers={"WWW-Authenticate": 'Basic realm="PromptMill", charset="UTF-8"'},
            )

        return self._reject_body(headers)

    @staticmethod
    def _reject_body(headers: Headers) -> PlainTextResponse | None:
        """Refuse bodies that are too large or do not declare their size."""
        if "transfer-encoding" in headers:
            return PlainTextResponse("Content-Length required", status_code=411)
        length = headers.get("content-length", "0")
        if not (length.isascii() and length.isdigit()):
            return PlainTextResponse("Invalid Content-Length", status_code=400)
        if int(length) > MAX_BODY_BYTES:
            return PlainTextResponse("Request body too large", status_code=413)
        return None

    def _is_authenticated(self, headers: Headers) -> bool:
        """Check the password from Basic (any user name) or Bearer credentials."""
        scheme, _, credentials = headers.get("authorization", "").partition(" ")
        match scheme.lower():
            case "bearer":
                # Starlette decodes headers as latin-1; undo it to get the raw bytes.
                supplied = credentials.strip().encode("latin-1")
            case "basic":
                try:
                    decoded = base64.b64decode(credentials.strip(), validate=True)
                except ValueError:
                    return False
                supplied = decoded.partition(b":")[2]
            case _:
                return False
        return self._password is not None and secrets.compare_digest(supplied, self._password)
