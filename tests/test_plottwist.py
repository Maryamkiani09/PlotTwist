"""Automated tests: `pytest -q` from the repository root.  They check the algorithms, the rule checker and the whole web app."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import plottwist_core as pc  # noqa: E402


@pytest.fixture(scope="session")
def eng():
    return pc.Engine(ROOT / "data" / "processed")


def test_dataset_loaded(eng):
    s = eng.stats()
    assert s["films"] == 6 and s["scenes"] == 1304 and s["dialogue_lines"] == 4301 and s["franchises"] == ["Lord of the Rings", "Star Wars"]


@pytest.mark.parametrize("preset", list(pc.PRESETS))
def test_selection_invariants(eng, preset):
    w, lam = pc.PRESETS[preset]
    for movie in eng.ctx:
        idx = eng.select(movie, w, K=12, lam=lam)
        c = eng.ctx[movie]
        assert len(idx) == len(set(idx)) == 12                                  # K distinct scenes
        assert all(c["elig"][i] for i in idx)                                   # only eligible scenes (no title pages / fragments)
        n = len(c["df"])
        for b in range(5):                                                      # one key scene in each fifth of the film
            assert any(int(b * n / 5) <= i < int((b + 1) * n / 5) for i in idx)


def test_selection_is_deterministic(eng):
    w, lam = pc.PRESETS["Recommended (tuned on story events)"]
    assert eng.select("A New Hope", w, 12, lam) == eng.select("A New Hope", w, 12, lam)


def test_title_page_is_never_selected(eng):
    w, lam = pc.PRESETS["Recommended (tuned on story events)"]
    g = eng.ctx["The Two Towers"]["df"]
    assert not any("Title:" in g["label"][i] for i in eng.select("The Two Towers", w, 12, lam))


def test_broken_characters_are_repaired():
    assert pc.fix_text("Th\ufffdoden and Helm\ufffds Deep, \ufffdowyn") == "Théoden and Helm's Deep, Éowyn"


def test_panels_have_required_structure(eng):
    w, lam = pc.PRESETS["Recommended (tuned on story events)"]
    panels, table, recap = eng.catchup(eng.films("Lord of the Rings")[:2], w, lam, 12, 4)
    assert len(panels) >= 16 and len(table) == 8 and set(recap) == set(eng.films("Lord of the Rings")[:2])
    assert [p["panel_id"] for p in panels] == list(range(1, len(panels) + 1))
    for p in panels:
        assert {"shot", "caption", "bubble", "image_prompt", "setting", "characters"} <= set(p)
        if p["bubble"]:
            assert len(p["bubble"]["text"].split()) <= 19                       # speech bubble limit
        assert "\ufffd" not in p["caption"] and "[" not in p["caption"]


def test_comic_pages_render(eng):
    w, lam = pc.PRESETS["Recommended (tuned on story events)"]
    panels, _, _ = eng.catchup(eng.films("Star Wars")[:1], w, lam, 12, 3)
    pages = eng.compose_pages(panels, title="test")
    assert len(pages) == int(np.ceil(len(panels) / 6)) and pages[0].size[0] == 2 * eng.PW + 3 * eng.PAD


@pytest.mark.parametrize("query,film", [("Luke fires proton torpedoes into the exhaust port of the Death Star", "A New Hope"),
                                         ("Han Solo is frozen in carbonite at Cloud City", "The Empire Strikes Back"),
                                         ("Gandalf fights the Balrog on the bridge", "The Fellowship of the Ring"),
                                         ("Frodo and Sam climb Mount Doom", "The Return of the King")])
def test_retrieval_finds_right_film(eng, query, film):
    assert film in list(eng.retrieve(query, k=3)["movie"])


def test_rule_checker_catches_violations(eng):
    msgs, rows = eng.build_messages("What if Frodo gave the Ring to Gollum?", "Lord of the Rings", 3)
    good = "Panel 1: Frodo hands the Ring to Gollum. Panel 2: Gollum clutches it while Sam watches. Panel 3: Gollum falls into the fire."
    assert eng.check_answer(good, "What if Frodo gave the Ring to Gollum?", rows) == []
    long_bad = "Panel 1: " + "word " * 130 + "Panel 2: x Panel 3: y"
    assert any("words" in p for p in eng.check_answer(long_bad, "q", rows))
    assert any("panels" in p for p in eng.check_answer("Frodo walks.", "q", rows))


def test_what_if_retries_once_when_rules_are_broken(eng):
    answers = iter(["Panel 1: a. " * 80, "Panel 1: Frodo hands over the Ring. Panel 2: Gollum rejoices. Panel 3: He falls into the fire."])
    calls = []
    res = eng.what_if("What if Frodo gave the Ring to Gollum?", "Lord of the Rings", llm=lambda m: calls.append(len(m)) or next(answers))
    assert len(calls) == 2 and calls[1] > calls[0] and res["problems"] == [] and len(res["attempts"]) == 2


def test_what_if_works_without_ai(eng):
    res = eng.what_if("What if Han Solo had not returned?", "Star Wars", llm=lambda m: None)
    assert res["answer"] is None and len(res["context"]) == 3


def test_character_card_and_figures(eng):
    card = eng.character_card("Star Wars", "LUKE")
    assert card["rank"] == 1 and card["per_film"].sum() == card["lines"]
    assert eng.network_figure("Star Wars", focus="LUKE") is not None and eng.timeline_figure("Lord of the Rings", "FRODO") is not None


def test_web_app_end_to_end():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=180).run()
    assert not at.exception
    at.selectbox(key="target").select("The Return of the King")
    at.button(key="go_catchup").click().run()
    assert not at.exception and at.session_state["catchup"]["panels"] and len(at.session_state["catchup"]["pages"]) >= 1
    at.radio(key="franchise").set_value("Star Wars").run()
    at.selectbox(key="char").select("LEIA").run()
    assert not at.exception
    at.checkbox(key="use_ai").set_value(False).run()
    at.text_input(key="q").set_value("What if Luke had refused to leave Tatooine?").run()
    at.button(key="ask").click().run()
    assert not at.exception and len(at.session_state["whatif"]["res"]["context"]) == 3


def test_art_cache_roundtrip_and_fallback_art(eng, tmp_path):
    from PIL import Image
    prompt = "wide establishing shot of Bag End, test"
    assert pc.cached_art(prompt, tmp_path) is None
    pc.save_art(prompt, Image.new("RGB", (40, 30), (200, 10, 10)), tmp_path)
    assert pc.cached_art(prompt, tmp_path).size == (40, 30)
    w, lam = pc.PRESETS["Recommended (tuned on story events)"]
    panels, _, _ = eng.catchup(eng.films("Star Wars")[:1], w, lam, 12, 3)
    for p in panels:                                         # built-in art is drawn for every kind of shot and setting
        assert eng.draw_panel(p).size == (eng.PW, eng.PH)
