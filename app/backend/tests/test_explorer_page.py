"""The built explorer page against the API's content security policy (offline, no server).

Skipped when the frontend has not been built (``scripts/fe npm run build``)."""

import re

import pytest
from fastapi.testclient import TestClient

from hugin.api.app import CONTENT_SECURITY_POLICY, create_app
from hugin.core.config import REPO_ROOT

pytestmark = pytest.mark.unit

DIST = REPO_ROOT / "app" / "frontend" / "dist" / "hugin-explorer" / "browser"

needs_build = pytest.mark.skipif(not (DIST / "index.html").is_file(), reason="frontend not built")


@needs_build
def test_the_built_page_runs_nothing_inline_and_loads_nothing_external():
    html = (DIST / "index.html").read_text(encoding="utf-8")
    for script in re.findall(r"<script\b([^>]*)>", html):
        assert re.search(r'\bsrc="[^":/]+"', script), f"inline or external script: {script}"
    assert not re.search(r"<style\b", html)
    assert not re.search(r"\sstyle\s*=", html)
    assert not re.search(r"\son[a-z]+\s*=", html), "an inline event handler"
    for ref in re.findall(r'(?:src|href)="([^"]*)"', html):
        assert not re.match(r"(?:[a-z]+:)?//|[a-z]+:", ref), f"external reference {ref}"


@needs_build
def test_the_built_styles_and_scripts_reach_no_other_origin():
    css = next(DIST.glob("styles-*.css")).read_text(encoding="utf-8")
    assert "@import" not in css
    assert not re.search(r"url\(\s*['\"]?(?:https?:)?//", css)
    js = next(DIST.glob("main-*.js")).read_text(encoding="utf-8")
    foreign = set(re.findall(r"https?://[^\s\"'`)]+", js))
    # Namespace identifiers of the DOM, never fetched.
    assert {u for u in foreign if "w3.org" not in u} == set()


@needs_build
def test_every_file_of_the_build_is_served_with_the_policy_and_is_revalidated() -> None:
    class _NoData:
        pass

    app = create_app(_NoData(), frontend_dir=DIST)  # type: ignore[arg-type]
    client = TestClient(app, base_url="http://127.0.0.1")
    names = [p.name for p in DIST.iterdir() if p.is_file()]
    assert "index.html" in names
    for name in names:
        response = client.get(f"/{name}")
        assert response.status_code == 200, name
        assert response.headers["content-security-policy"] == CONTENT_SECURITY_POLICY, name
        assert response.headers["cache-control"] == "no-cache", name
