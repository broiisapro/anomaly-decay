"""Browser test for the built companion page in ``report/_site``.

Skipped unless ``RUN_BROWSER_TESTS=1``. Build the site first with ``make site`` and install
Chromium with ``uv run playwright install chromium``. The site directory defaults to
``report/_site`` and can point at a copy with ``COMPANION_SITE_DIR``.
"""

from __future__ import annotations

import csv
import functools
import http.server
import json
import os
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from urllib.parse import unquote, urlsplit

import pytest
from playwright.sync_api import (
    ConsoleMessage,
    Error,
    Page,
    Response,
    expect,
    sync_playwright,
)

REPO_ROOT = Path(__file__).parents[2]
SITE_DIR = Path(os.environ.get("COMPANION_SITE_DIR", REPO_ROOT / "report" / "_site"))
RESULTS_DIR = REPO_ROOT / "results"
PREDICTOR = "Mom12m"
BASE_PATHS = ("", "/anomaly-decay")
WINDOW_LABELS = {
    "in_sample": "In-sample",
    "post_sample": "Post-sample",
    "post_publication": "Post-publication",
}
EVENT_LABELS = (
    "Sample end (year 0 = first post-sample year)",
    "Publication (year 0 = first post-publication year)",
)

pytestmark = [
    pytest.mark.browser,
    pytest.mark.network,
    pytest.mark.skipif(
        os.environ.get("RUN_BROWSER_TESTS") != "1",
        reason="browser test: set RUN_BROWSER_TESTS=1 and install Chromium",
    ),
]


@contextmanager
def _serve_site(site_dir: Path, base_path: str) -> Iterator[str]:
    """Serve ``site_dir`` under ``base_path`` on a free local port."""
    prefix = base_path.rstrip("/") + "/"

    class SiteHandler(http.server.SimpleHTTPRequestHandler):
        def translate_path(self, path: str) -> str:
            url_path = urlsplit(path).path
            if not url_path.startswith(prefix):
                return str(site_dir / ".__missing__")
            relative = unquote(url_path[len(prefix) :])
            parts = [part for part in relative.split("/") if part not in ("", ".", "..")]
            return str(site_dir.joinpath(*parts))

        def log_message(self, format: str, *args: object) -> None:
            return None

    handler = functools.partial(SiteHandler, directory=str(site_dir))
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}{base_path}/"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def _index_names(site_dir: Path) -> list[str]:
    index = json.loads((site_dir / "data" / "predictors.json").read_text(encoding="utf-8"))
    return [row["signalname"] for row in index]


def _window_rows(predictor: str) -> dict[str, tuple[str, str, str]]:
    with (RESULTS_DIR / "predictor_summary.csv").open(newline="", encoding="utf-8") as handle:
        return {
            row["window"]: (
                f"{float(row['mean_ret']):.3f}",
                f"{float(row['se_mean']):.3f}",
                row["n_months"],
            )
            for row in csv.DictReader(handle)
            if row["signalname"] == predictor
        }


def _event_point_counts(predictor: str) -> dict[str, int]:
    counts = {"sample_end": 0, "publication": 0}
    with (RESULTS_DIR / "predictor_event_time.csv").open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["signalname"] == predictor:
                counts[row["anchor"]] += 1
    return counts


def _table_values(page: Page) -> dict[str, list[str]]:
    values: dict[str, list[str]] = {}
    rows = page.locator("#ojs-cell-3 table tbody tr")
    for index in range(rows.count()):
        cells = rows.nth(index).locator("td")
        cells_text = [cells.nth(column).inner_text() for column in range(cells.count())]
        values[cells_text[0]] = cells_text
    return values


def _expect_profile(page: Page, console_errors: list[str], page_errors: list[str]) -> None:
    heading = page.locator("#ojs-cell-3 h3")
    try:
        expect(heading).to_have_text(PREDICTOR, timeout=15_000)
    except AssertionError as error:
        cell_text = page.locator("#ojs-cell-3").inner_text(timeout=5_000)
        short_errors = [message[:200] for message in console_errors]
        raise AssertionError(
            f"companion profile did not render for {PREDICTOR}; "
            f"cell text: {cell_text!r}; console errors: {short_errors!r}; "
            f"page errors: {page_errors!r}"
        ) from error


@pytest.mark.parametrize("base_path", BASE_PATHS)
def test_companion_page_loads_and_explores_a_predictor(base_path: str) -> None:
    site_dir = SITE_DIR.resolve()
    assert (site_dir / "companion.html").is_file(), "run `make site` before the browser test"
    expected_names = _index_names(site_dir)
    matches = [name for name in expected_names if PREDICTOR.lower() in name.lower()]
    assert PREDICTOR in matches
    assert len(matches) < len(expected_names)

    with _serve_site(site_dir, base_path) as base_url, sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        try:
            page = browser.new_page()
            page.set_default_timeout(60_000)
            console_errors: list[str] = []
            page_errors: list[str] = []
            data_responses: list[tuple[str, int]] = []

            def on_console(message: ConsoleMessage) -> None:
                if message.type == "error":
                    console_errors.append(message.text)

            def on_pageerror(error: Error) -> None:
                page_errors.append(str(error))

            def on_response(response: Response) -> None:
                if "/data/predictors" in response.url:
                    data_responses.append((response.url, response.status))

            page.on("console", on_console)
            page.on("pageerror", on_pageerror)
            page.on("response", on_response)

            page.goto(f"{base_url}companion.html")
            select = page.locator("select")
            expect(select).to_be_visible()
            expect(select.locator("option")).to_have_count(len(expected_names))
            assert console_errors == []
            assert page_errors == []

            search = page.locator("input[type=search]")
            expect(search).to_be_visible()
            search.fill(PREDICTOR)
            options = select.locator("option")
            expect(options).to_have_count(len(matches))
            expect(options).to_have_text(matches)
            select.select_option(label=PREDICTOR)

            _expect_profile(page, console_errors, page_errors)

            expect(page.locator("#ojs-cell-3 table thead")).to_contain_text("Months")
            expected_windows = _window_rows(PREDICTOR)
            assert set(expected_windows) == set(WINDOW_LABELS)
            expect(page.locator("#ojs-cell-3 table tbody tr")).to_have_count(3)
            rendered = _table_values(page)
            for window, label in WINDOW_LABELS.items():
                mean, se, months = expected_windows[window]
                assert rendered[label] == [label, mean, se, months]

            expect(page.locator("#ojs-cell-3 h5")).to_have_text(list(EVENT_LABELS))
            event_charts = page.locator("#ojs-cell-3 h5 + svg")
            expect(event_charts).to_have_count(len(EVENT_LABELS))
            point_counts = _event_point_counts(PREDICTOR)
            for index, anchor in enumerate(("sample_end", "publication")):
                chart = event_charts.nth(index)
                assert point_counts[anchor] > 0
                expect(chart.locator("circle")).to_have_count(point_counts[anchor])
                assert chart.locator("path").count() > 0

            predictor_data_prefix = f"{base_url}data/predictors"
            assert data_responses
            for url, status in data_responses:
                assert url.startswith(predictor_data_prefix)
                assert status == 200
            assert (f"{predictor_data_prefix}.json", 200) in data_responses
            assert (f"{predictor_data_prefix}/{PREDICTOR}.json", 200) in data_responses
            assert console_errors == []
            assert page_errors == []
        finally:
            browser.close()
