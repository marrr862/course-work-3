"""One switch for everything that searches the internet on its own: Google News and outlet RSS feeds, Wikipedia,
Google Fact Check Tools. Off by default since 2026-11-29: the site and bot answer from the trained models and the
local archive only. LIVE_SEARCH=1 turns it on; NEWS_SEARCH / FACTCHECK_SEARCH (0 or 1) still override one part.
A link the user types in (/verify source_urls) is still fetched: that is the user's own source, not a search."""
import os


def enabled(part=None):
    value = os.environ.get(part) if part else None
    return (value if value is not None else os.environ.get('LIVE_SEARCH', '0')) != '0'
