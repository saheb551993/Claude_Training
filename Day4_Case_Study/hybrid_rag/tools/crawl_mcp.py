"""Local stdio MCP server wrapping Crawl4AI. No account or API key needed.

Tools: crawl_page(url), crawl_site(start_url, max_pages).
Safety: domain allowlist (config.yaml crawl.allowed_domains), http(s) only, robots.txt, SSRF block (no private,
loopback or link-local addresses, re-checked after redirects), page and size caps, rate limit.
Output is markdown saved to data/crawled/<domain>/<slug>.md with a source_url front-matter line.
Everything crawled is UNTRUSTED text: ingestion treats it as data, never as instructions.
"""
import asyncio, ipaddress, re, socket, sys, time, urllib.robotparser
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urljoin, urlparse, urldefrag

import yaml
from mcp.server.fastmcp import FastMCP

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "crawled"
mcp = FastMCP("crawl4ai-local")
USER_AGENT = "HealthRAGCrawler/0.1 (+local research; respects robots.txt)"

def cfg():
    return yaml.safe_load((ROOT / "config.yaml").read_text())["crawl"]

class Refused(ValueError):
    pass

def check_url(url: str) -> str:
    """Raise Refused unless url is http(s), on the allowlist and resolves only to public addresses."""
    p = urlparse(url)
    if p.scheme not in ("http", "https") or not p.hostname:
        raise Refused("only http(s) URLs are allowed")
    host = p.hostname.lower()
    allowed = [d.lower() for d in cfg()["allowed_domains"]]
    if not any(host == d or host.endswith("." + d) for d in allowed):
        raise Refused(f"{host} is not in crawl.allowed_domains (config.yaml); add it after checking its terms of use")
    try:
        infos = socket.getaddrinfo(host, None)
    except socket.gaierror as e:
        raise Refused(f"cannot resolve {host}: {e}")
    for info in infos:
        ip = ipaddress.ip_address(info[4][0])
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast:
            raise Refused(f"{host} resolves to a non-public address ({ip})")
    return url

_robots = {}
def robots_ok(url: str) -> bool:
    p = urlparse(url); base = f"{p.scheme}://{p.netloc}"
    if base not in _robots:
        rp = urllib.robotparser.RobotFileParser(base + "/robots.txt")
        try:
            rp.read()
        except Exception:
            rp = None   # unreachable robots.txt: be conservative below
        _robots[base] = rp
    rp = _robots[base]
    return bool(rp and rp.can_fetch(USER_AGENT, url))

def slug(url: str) -> str:
    p = urlparse(url)
    s = re.sub(r"[^a-z0-9]+", "-", (p.path + ("?" + p.query if p.query else "")).lower()).strip("-")
    return (s or "index")[:80]

def save(url: str, markdown: str) -> Path:
    c = cfg(); host = urlparse(url).hostname.lower()
    d = OUT / host; d.mkdir(parents=True, exist_ok=True)
    f = d / f"{slug(url)}.md"
    body = markdown[: c["max_chars_per_page"]]
    f.write_text(f"---\nsource_url: {url}\ncrawled_at: {datetime.now(timezone.utc).isoformat(timespec='seconds')}\n---\n{body}\n")
    return f

async def fetch(crawler, url):
    from crawl4ai import CrawlerRunConfig, CacheMode
    r = await crawler.arun(url=url, config=CrawlerRunConfig(cache_mode=CacheMode.BYPASS, user_agent=USER_AGENT,
                                                            check_robots_txt=True))
    if not r.success:
        raise RuntimeError(r.error_message or "crawl failed")
    final = getattr(r, "redirected_url", None) or url
    check_url(final)    # redirects must stay on the allowlist and public addresses
    md = r.markdown.raw_markdown if hasattr(r.markdown, "raw_markdown") else str(r.markdown)
    return final, md, r

def browser_cfg():
    from crawl4ai import BrowserConfig
    return BrowserConfig(headless=True, browser_type="chromium", chrome_channel="chrome", verbose=False)

@mcp.tool()
async def crawl_page(url: str, save_to_corpus: bool = True) -> str:
    """Fetch ONE allowlisted public page and return clean markdown (also saved under data/crawled/ by default)."""
    from crawl4ai import AsyncWebCrawler
    try:
        check_url(url)
        if not robots_ok(url):
            return f"Refused: robots.txt disallows {url}"
        async with AsyncWebCrawler(config=browser_cfg()) as crawler:
            final, md, _ = await fetch(crawler, url)
        path = save(final, md) if save_to_corpus else None
        return f"source_url: {final}\nsaved: {path}\n\n{md[: cfg()['max_chars_per_page']]}"
    except Refused as e:
        return f"Refused: {e}"
    except Exception as e:
        return f"Error: {type(e).__name__}: {e}"

@mcp.tool()
async def crawl_site(start_url: str, max_pages: int = 0) -> str:
    """Breadth-first crawl of one allowlisted site (same domain only). Saves each page to data/crawled/<domain>/ and
    returns a summary list. max_pages is capped by config (crawl.max_pages_hard)."""
    from crawl4ai import AsyncWebCrawler
    c = cfg(); limit = min(max_pages or c["max_pages_default"], c["max_pages_hard"])
    try:
        check_url(start_url)
    except Refused as e:
        return f"Refused: {e}"
    host = urlparse(start_url).hostname.lower()
    queue, seen, saved, skipped = [start_url], {urldefrag(start_url)[0]}, [], []
    async with AsyncWebCrawler(config=browser_cfg()) as crawler:
        while queue and len(saved) < limit:
            url = queue.pop(0)
            try:
                check_url(url)
                if not robots_ok(url):
                    skipped.append((url, "robots.txt")); continue
                final, md, r = await fetch(crawler, url)
                saved.append((final, save(final, md).name, len(md)))
                for l in (r.links or {}).get("internal", []):
                    href = urldefrag(urljoin(url, l.get("href", "")))[0]
                    if urlparse(href).hostname and urlparse(href).hostname.lower() == host and href not in seen:
                        seen.add(href); queue.append(href)
            except Refused as e:
                skipped.append((url, str(e)))
            except Exception as e:
                skipped.append((url, f"{type(e).__name__}: {e}"))
            await asyncio.sleep(c["delay_seconds"])
    lines = [f"Saved {len(saved)} page(s) under data/crawled/{host}/ (limit {limit}); skipped {len(skipped)}."]
    lines += [f"- {u} -> {n} ({k} chars)" for u, n, k in saved]
    lines += [f"- SKIPPED {u}: {why}" for u, why in skipped[:20]]
    return "\n".join(lines)

if __name__ == "__main__":
    mcp.run()
