"""Optional web discovery and public-page inspection. Provider endpoints are operator configuration."""
import hashlib
import http.client
import ipaddress
import json
import os
import socket
import ssl
from dataclasses import dataclass, field
from datetime import date
from time import monotonic
from typing import Protocol
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urljoin, urlsplit, urlunsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

from bs4 import BeautifulSoup

from argus.conversation_store import utc_now

MAX_RESPONSE = 1_500_000
PAGE_IDLE_TIMEOUT = 3.0


class WebError(ValueError):
    pass


def public_url(url):
    try:
        parts = urlsplit(url)
        host = (parts.hostname or "").rstrip(".").lower().encode("idna").decode("ascii")
        port = parts.port
    except (ValueError, UnicodeError) as exc:
        raise WebError("Invalid public source URL") from exc
    if (parts.scheme not in {"https", "http"} or not host or parts.username is not None
            or port not in {None, 443 if parts.scheme == "https" else 80}
            or "." not in host or len(url) > 2500
            or any(ord(char) < 33 or char == chr(92) for char in url)):
        raise WebError("Only ordinary public HTTP or HTTPS source URLs are allowed")
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        if not all(label and all(c.isascii() and (c.isalnum() or c == "-") for c in label)
                   for label in host.split(".")):
            raise WebError("Invalid public source hostname")
    else:
        if not global_ip(address):
            raise WebError("Source must resolve to a public address")
    return urlunsplit((parts.scheme, host, parts.path or "/", parts.query, ""))


def global_ip(ip):
    ip = getattr(ip, "ipv4_mapped", None) or ip
    return ip.is_global and not ip.is_multicast and not ip.is_reserved


def resolve_public(host, port):
    addresses = tuple(dict.fromkeys(item[4][0] for item in socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)))
    if not addresses or any(not global_ip(ipaddress.ip_address(value)) for value in addresses):
        raise WebError("Source must resolve only to public addresses")
    return addresses


def limited_read(response, deadline):
    value = bytearray()
    while len(value) <= MAX_RESPONSE:
        if monotonic() >= deadline:
            raise WebError("Web response took too long")
        block = response.read1(min(65536, MAX_RESPONSE + 1 - len(value)))
        if not block:
            return bytes(value)
        value.extend(block)
    raise WebError("Response exceeds the web size limit")


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def provider_json(request):
    deadline = monotonic() + 10
    try:
        with build_opener(ProxyHandler({}), NoRedirect()).open(request, timeout=9) as response:
            payload = json.loads(limited_read(response, deadline))
    except HTTPError as exc:
        message = {401: "credentials were rejected", 403: "access was refused", 429: "rate limit reached"}
        raise WebError(f"Web search {message.get(exc.code, 'provider returned HTTP ' + str(exc.code))}") from None
    except (URLError, OSError, ValueError):
        raise WebError("Web search provider is unreachable or returned invalid data") from None
    return payload


def provider_request(request):
    payload = provider_json(request)
    if not isinstance(payload, dict) or not isinstance(payload.get("results"), list):
        raise WebError("Web search provider returned an invalid result list")
    return payload["results"]


def request_public_page(parts, deadline):
    host = parts.hostname
    tls = parts.scheme == "https"
    port = 443 if tls else 80
    addresses = resolve_public(host, port)
    target = parts.path + ("?" + parts.query if parts.query else "")
    context = ssl.create_default_context() if tls else None
    error = None
    primary = addresses[0]
    alternate = next((ip for ip in addresses[1:] if (":" in ip) != (":" in primary)), None)
    if alternate is None and len(addresses) > 1:
        alternate = addresses[1]
    attempts = (primary, alternate) if alternate else (primary,)
    for ip in attempts:
        remaining = deadline - monotonic()
        if remaining <= 0:
            break
        timeout = min(PAGE_IDLE_TIMEOUT, remaining)
        # Pin the connection to the validated address. The original host still
        # supplies the HTTP Host header and the hostname for TLS validation.
        connection = (http.client.HTTPSConnection(host, port, timeout=timeout, context=context)
                      if tls else http.client.HTTPConnection(host, port, timeout=timeout))
        try:
            connection.sock = socket.create_connection((ip, port), timeout)
            if context is not None:
                connection.sock = context.wrap_socket(connection.sock, server_hostname=host)
            remaining = deadline - monotonic()
            if remaining <= 0:
                raise TimeoutError("Publisher request exceeded its deadline")
            connection.sock.settimeout(min(PAGE_IDLE_TIMEOUT, remaining))
            connection.request("GET", target, headers={"User-Agent": "ARGUSResearch/1.0",
                               "Accept": "text/html,text/plain", "Accept-Encoding": "identity",
                               "Connection": "close"})
            return connection, connection.getresponse()
        except (OSError, http.client.HTTPException) as exc:
            connection.close()
            error = exc
    if isinstance(error, TimeoutError) or monotonic() >= deadline:
        raise WebError("Publisher page timed out") from error
    raise WebError("Publisher page could not be reached") from error


def read_public_page(url):
    deadline = monotonic() + 9
    for _ in range(4):
        url = public_url(url)
        parts = urlsplit(url)
        if deadline <= monotonic():
            raise WebError("Web page request timed out")
        try:
            connection, response = request_public_page(parts, deadline)
            try:
                with response:
                    if response.status in {301, 302, 303, 307, 308}:
                        location = response.getheader("Location")
                        target = public_url(urljoin(url, location)) if location else ""
                        if not target or (parts.scheme == "https" and not target.startswith("https://")):
                            raise WebError("The page redirected to an ineligible location")
                        url = target
                        continue
                    if response.status != 200:
                        raise WebError(f"Web page unavailable (HTTP {response.status})")
                    content_type = response.headers.get_content_type()
                    if content_type not in {"text/html", "application/xhtml+xml", "text/plain"}:
                        raise WebError("Source is not a supported public text page")
                    if response.getheader("Content-Encoding", "identity") != "identity":
                        raise WebError("Unsupported page content encoding")
                    raw = limited_read(response, deadline)
                    encoding = response.headers.get_content_charset() or "utf-8"
            finally:
                connection.close()
        except TimeoutError as exc:
            raise WebError("Publisher page timed out") from exc
        except (OSError, http.client.HTTPException, LookupError) as exc:
            raise WebError("Publisher page could not be reached") from exc
        return url, raw.decode(encoding if encoding.lower() in {"utf-8", "utf8", "ascii", "iso-8859-1", "windows-1252"} else "utf-8", "replace"), content_type
    raise WebError("Public page exceeded the redirect limit")


def publication_date(value):
    try:
        if not isinstance(value, str) or (len(value) != 10 and (len(value) < 12 or value[10] not in "T ")):
            return None
        return date.fromisoformat(value[:10]).isoformat()
    except ValueError:
        return None


def page_text(raw, content_type):
    if content_type == "text/plain":
        return "", None, None, raw.strip()
    soup = BeautifulSoup(raw, "html.parser")
    title = soup.title.get_text(" ", strip=True)[:240] if soup.title else ""
    author = soup.find("meta", property="og:site_name")
    publisher = author.get("content", "")[:120] if author else None
    published = None
    for attr, value in (("property", "article:published_time"), ("name", "datePublished"),
                        ("itemprop", "datePublished")):
        tag = soup.find("meta", attrs={attr: value})
        if tag and (published := publication_date(tag.get("content"))):
            break
    for tag in soup(["script", "style", "noscript", "nav", "footer", "header", "aside", "form"]):
        tag.decompose()
    main = soup.find("article") or soup.find("main") or soup.body or soup
    return title, publisher, published, main.get_text("\n", strip=True)


class SearchProvider(Protocol):
    def search(self, query: str, limit: int, cutoff: date | None) -> list[dict]: ...


@dataclass(frozen=True)
class BraveSearch:
    key: str = field(repr=False)

    def search(self, query, limit, cutoff):
        if len(query) > 600 or len(query.split()) > 75:
            raise WebError("Shorten the Brave search to at most 600 characters and 75 words")
        # Brave's page age can reflect an edit. Enforce the publication cutoff
        # using metadata from the publisher page when the lead is opened.
        params = urlencode({"q": query, "count": min(limit * 2, 8), "result_filter": "web",
                            "text_decorations": "false"})
        request = Request(f"https://api.search.brave.com/res/v1/web/search?{params}",
                          headers={"Accept": "application/json", "X-Subscription-Token": self.key})
        payload = provider_json(request)
        if not isinstance(payload, dict) or payload.get("type") != "search":
            raise WebError("Brave returned an invalid search response")
        web = payload.get("web")
        if web is None:
            return []
        if not isinstance(web, dict) or not isinstance(web.get("results"), list):
            raise WebError("Brave returned an invalid result list")
        return web["results"]


@dataclass(frozen=True)
class Tavily:
    key: str

    def search(self, query, limit, cutoff):
        body = {"query": query, "max_results": limit, "search_depth": "basic",
                "include_answer": False, "include_published_date": True}
        if cutoff:
            body.update(end_date=cutoff.isoformat(), filter_by_published_date=True)
        return provider_request(Request("https://api.tavily.com/search", json.dumps(body).encode(),
                                {"Authorization": f"Bearer {self.key}", "Content-Type": "application/json"}))


@dataclass(frozen=True)
class SearXNG:
    endpoint: str

    def search(self, query, limit, cutoff):
        params = urlencode({"q": query, "format": "json", "language": "en"})
        return provider_request(Request(self.endpoint.rstrip("/") + "/search?" + params,
                                        headers={"Accept": "application/json"}))[:limit]


def configured_provider(env=None):
    env = os.environ if env is None else env
    mode = env.get("ARGUS_WEB_PROVIDER", "").strip().lower()
    if mode == "brave":
        key = env.get("BRAVE_SEARCH_API_KEY", "").strip()
        return BraveSearch(key) if key else None
    if mode == "searxng":
        url = env.get("ARGUS_SEARXNG_URL", "").strip()
        try:
            parts = urlsplit(url)
        except ValueError:
            return None
        if (parts.scheme in {"http", "https"} and parts.hostname and not parts.username
                and not parts.query and not parts.fragment):
            return SearXNG(url)
    elif mode in {"", "tavily"} and (key := env.get("TAVILY_API_KEY", "").strip()):
        return Tavily(key)
    return None


def search_results(provider, query, limit, cutoff):
    sources = {}
    retrieved = utc_now()
    discovery_only = isinstance(provider, BraveSearch)
    for entry in provider.search(query, limit, cutoff):
        if not isinstance(entry, dict):
            continue
        try:
            url = public_url(str(entry.get("url") or ""))
        except WebError:
            continue
        title = str(entry.get("title") or urlsplit(url).hostname)[:240]
        if discovery_only:
            sources.setdefault(url, {"source_url": url, "title": title})
            continue
        day = publication_date(entry.get("published_date") or entry.get("publishedDate"))
        if cutoff and (not day or day > cutoff.isoformat()):
            continue
        excerpt = str(entry.get("content") or "").strip()[:900]
        if excerpt:
            sources.setdefault(url, web_evidence(url, title, None, day, retrieved,
                                                 excerpt, kind="search excerpt"))
        if len(sources) >= limit:
            break
    if not discovery_only:
        return list(sources.values())

    # Keep Brave's order within each group. Offer different publishers first
    # so a slow server does not account for every lead the agent can choose.
    by_host = {}
    alternates = []
    for source in sources.values():
        host = urlsplit(source["source_url"]).hostname
        if host in by_host:
            alternates.append(source)
        else:
            by_host[host] = source
    return [*by_host.values(), *alternates][:limit]


def web_evidence(url, title, publisher, day, retrieved, text, *, kind):
    sha = hashlib.sha256(text.encode()).hexdigest()
    return {"origin": "web", "source_url": url, "title": title, "issuer": publisher or urlsplit(url).hostname,
            "publication_date": day, "retrieved_at": retrieved, "sha256": sha,
            "evidence_id": hashlib.sha256((url + sha).encode()).hexdigest(), "anchor": kind,
            "span_start": 0, "span_end": len(text), "text": text}
