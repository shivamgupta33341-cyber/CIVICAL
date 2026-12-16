"""SSRF-safe public image URL fetching utilities for CIVICAL."""

from __future__ import annotations

import ipaddress
import socket
from urllib.parse import urljoin, urlparse

import requests


ALLOWED_SCHEMES = {"http", "https"}
MAX_REDIRECTS = 3


def _assert_public_host(hostname: str) -> None:
    if not hostname:
        raise ValueError("URL hostname is missing")
    lowered = hostname.strip().lower()
    if lowered in {"localhost", "127.0.0.1", "::1"} or lowered.endswith(".local"):
        raise ValueError("Local or private hostnames are not permitted")

    try:
        infos = socket.getaddrinfo(hostname, None)
    except socket.gaierror as exc:
        raise ValueError(f"Could not resolve hostname: {hostname}") from exc

    if not infos:
        raise ValueError(f"No IP addresses found for {hostname}")

    for info in infos:
        ip_str = info[4][0].split("%")[0]
        ip_obj = ipaddress.ip_address(ip_str)
        if (
            ip_obj.is_private
            or ip_obj.is_loopback
            or ip_obj.is_link_local
            or ip_obj.is_multicast
            or ip_obj.is_reserved
            or ip_obj.is_unspecified
        ):
            raise ValueError("URLs resolving to private or internal networks are blocked")


def fetch_public_image_bytes(url: str, max_bytes: int) -> tuple[bytes, str]:
    """Fetch image bytes from a validated public http(s) URL with redirect/size guards."""
    current_url = url.strip()
    session = requests.Session()
    session.headers.update({"User-Agent": "CIVICAL-ImageCheck/2.0"})

    for _ in range(MAX_REDIRECTS + 1):
        parsed = urlparse(current_url)
        if parsed.scheme.lower() not in ALLOWED_SCHEMES:
            raise ValueError("Only http:// and https:// URLs are supported")
        _assert_public_host(parsed.hostname or "")

        resp = session.get(
            current_url,
            stream=True,
            allow_redirects=False,
            timeout=(8, 20),
        )
        if resp.status_code in {301, 302, 303, 307, 308}:
            location = resp.headers.get("Location")
            resp.close()
            if not location:
                raise ValueError("Redirect missing Location header")
            current_url = urljoin(current_url, location)
            continue

        try:
            resp.raise_for_status()
            chunks: list[bytes] = []
            total = 0
            for chunk in resp.iter_content(chunk_size=65_536):
                if not chunk:
                    continue
                total += len(chunk)
                if total > max_bytes:
                    raise ValueError("Remote image exceeds maximum 10 MB limit")
                chunks.append(chunk)
            filename = (parsed.path.rsplit("/", 1)[-1] or "remote_image.jpg")[:120]
            return b"".join(chunks), filename
        finally:
            resp.close()

    raise ValueError("Too many redirects while fetching URL")
