from __future__ import annotations

import ipaddress
import socket
from urllib.parse import urlsplit

import requests
from bs4 import BeautifulSoup

from src.config import ALLOWED_FETCH_DOMAINS


def inspect_html(html: str) -> dict:
    soup = BeautifulSoup(html, "lxml")
    findings: list[str] = []
    password_fields = soup.find_all("input", {"type": "password"})
    forms = soup.find_all("form")
    external_actions = []
    hidden_inputs = []
    mismatched_links = []
    scripts = []
    redirects = []
    for form in forms:
        action = form.get("action", "").strip()
        if action and (action.startswith("http://") or action.startswith("https://")):
            external_actions.append(action)
    for field in soup.find_all("input"):
        if field.get("type", "").lower() == "hidden":
            hidden_inputs.append(field.get("name", "unnamed"))
    for anchor in soup.find_all("a", href=True):
        text = anchor.get_text(" ", strip=True).lower()
        href = anchor["href"].lower()
        if text and href.startswith(("http://", "https://")) and any(
            brand in text and brand not in href for brand in ("paypal", "amazon", "google", "apple")
        ):
            mismatched_links.append((text, href))
    for script in soup.find_all("script"):
        source = script.get("src", "")
        body = script.get_text(strip=True)
        if source or body:
            scripts.append(source or body[:120])
    for meta in soup.find_all("meta"):
        if meta.get("http-equiv", "").lower() == "refresh":
            redirects.append(meta.get("content", ""))
    title = soup.title.get_text(strip=True) if soup.title else ""
    if password_fields: findings.append(f"{len(password_fields)} password field(s) found.")
    if external_actions: findings.append(f"{len(external_actions)} external form action(s) found.")
    if hidden_inputs: findings.append(f"{len(hidden_inputs)} hidden input field(s) found.")
    if mismatched_links: findings.append(f"{len(mismatched_links)} mismatched link label(s) found.")
    if scripts: findings.append(f"{len(scripts)} script element(s) found.")
    if redirects: findings.append(f"{len(redirects)} meta redirect(s) found.")
    if not title or len(title) < 3: findings.append("Missing or suspicious page title.")
    score = min(100, len(findings) * 12 + (25 if password_fields and external_actions else 0))
    return {
        "score": score,
        "findings": findings,
        "password_fields": len(password_fields),
        "external_actions": external_actions,
        "hidden_inputs": hidden_inputs,
        "mismatched_links": mismatched_links,
        "scripts": scripts,
        "redirects": redirects,
        "title": title,
    }


def safe_live_fetch(url: str, timeout: float = 4.0) -> str:
    parsed = urlsplit(url)
    if parsed.scheme not in {"http", "https"}:
        raise ValueError("Only HTTP and HTTPS URLs are allowed.")
    host = (parsed.hostname or "").lower()
    if host not in ALLOWED_FETCH_DOMAINS:
        raise ValueError("Host is not on the explicit benign allowlist.")
    addresses = {info[4][0] for info in socket.getaddrinfo(host, parsed.port or 443)}
    for address in addresses:
        ip = ipaddress.ip_address(address)
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast:
            raise ValueError("Private or non-public IP addresses are blocked.")
    response = requests.get(url, timeout=timeout, allow_redirects=False, headers={
        "User-Agent": "AI-Scam-Detector-Safe-Inspection/1.0"
    })
    response.raise_for_status()
    if response.url != url:
        raise ValueError("Redirects are blocked in safe live fetch mode.")
    return response.text
