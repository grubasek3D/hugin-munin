"""Read the explorer's built index.html and say what the page's content security policy needs.

    python3 -I scripts/lib/explorer-page.py INDEX_HTML

Prints one line per file the page loads (``asset PATH``) and one per thing the policy forbids
(``problem TEXT``): an inline script, a style element or attribute, an event handler attribute,
an address on another origin or a ``<base>`` other than ``/``. Exit 0 when the page has no
problem and holds ``<app-root>``, 1 otherwise. Standard library only; used by
scripts/check-explorer-api.sh.
"""

import sys
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urlsplit

URL_ATTRIBUTES = {"src", "href"}


class Page(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.assets: list[str] = []
        self.problems: list[str] = []
        self.app_root = False
        self._script_open = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        values = dict(attrs)
        if tag == "app-root":
            self.app_root = True
        if tag == "style":
            self.problems.append("a <style> element")
        if tag == "script":
            self._script_open = True
            if not values.get("src"):
                self.problems.append("a <script> without src")
        for name, value in attrs:
            if name.startswith("on"):
                self.problems.append(f"an event handler attribute {name} on <{tag}>")
            if name == "style":
                self.problems.append(f"a style attribute on <{tag}>")
            if name in URL_ATTRIBUTES and value is not None:
                parts = urlsplit(value)
                if parts.scheme or parts.netloc or value.startswith("//"):
                    self.problems.append(f"an address on another origin: {value}")
                elif tag == "base":
                    if value != "/":
                        self.problems.append(f"<base href> is {value}, not /")
                else:
                    self.assets.append(value)

    def handle_endtag(self, tag: str) -> None:
        if tag == "script":
            self._script_open = False

    def handle_data(self, data: str) -> None:
        if self._script_open and data.strip():
            self.problems.append("an inline script body")


def main(path: str) -> int:
    page = Page()
    page.feed(Path(path).read_text(encoding="utf-8"))
    page.close()
    if not page.app_root:
        page.problems.append("no <app-root>")
    for asset in page.assets:
        print(f"asset {asset}")
    for problem in page.problems:
        print(f"problem {problem}")
    return 1 if page.problems else 0


if __name__ == "__main__":
    try:
        _, index_html = sys.argv
    except ValueError:
        print("usage: explorer-page.py INDEX_HTML", file=sys.stderr)
        sys.exit(64)
    sys.exit(main(index_html))
