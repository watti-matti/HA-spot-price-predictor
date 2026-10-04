"""v2.18.2 — the repair notice that points users to the new repository.

Home Assistant renders a repair issue from the integration's translations;
an issue whose translation key is missing shows up as a bare identifier,
and a placeholder that is not filled shows up as ``{url}``. Both would
leave users stranded on the unmaintained repository.
"""
from __future__ import annotations

import ast
import json
import pathlib

import pytest

PKG = pathlib.Path(__file__).resolve().parents[1] / "custom_components" / "spot_price_predictor"
ISSUE = "repository_moved"
NEW_URL = "https://github.com/watti-matti/spot-price-predictor"


def _init_constants() -> dict[str, str]:
    tree = ast.parse((PKG / "__init__.py").read_text(encoding="utf-8"))
    return {
        node.targets[0].id: node.value.value
        for node in tree.body
        if isinstance(node, ast.Assign)
        and isinstance(node.targets[0], ast.Name)
        and isinstance(node.value, ast.Constant)
    }


def test_the_issue_points_to_the_new_repository():
    consts = _init_constants()
    assert consts["REPOSITORY_MOVED_ISSUE"] == ISSUE
    assert consts["NEW_REPOSITORY_URL"] == NEW_URL


def test_the_issue_is_raised_on_setup():
    source = (PKG / "__init__.py").read_text(encoding="utf-8")
    setup = source[source.index("async def async_setup_entry"):]
    setup = setup[: setup.index("\nasync def ", 1)]
    assert "_raise_repository_moved_issue(hass)" in setup


@pytest.mark.parametrize("name", ["strings.json", "translations/en.json", "translations/fi.json"])
def test_every_language_has_the_notice(name):
    data = json.loads((PKG / name).read_text(encoding="utf-8"))
    issue = data["issues"][ISSUE]
    assert issue["title"].strip()
    assert "{url}" in issue["description"]
    assert "HA-spot-price-predictor" in issue["description"]


def test_the_manifest_points_to_the_new_repository():
    manifest = json.loads((PKG / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["version"] == "2.18.2"
    assert manifest["documentation"] == NEW_URL
