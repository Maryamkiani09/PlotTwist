"""PlotTwist -- AI-powered movie catch-up with comic-style visual summaries (Streamlit app).

Run locally:   streamlit run app.py
"""
import io
import json
import os
import time
import zipfile
from pathlib import Path

import pandas as pd
import streamlit as st

import plottwist_core as pc

st.set_page_config(page_title="PlotTwist — movie catch-up", page_icon="🎬", layout="wide")
DATA_DIR = Path(__file__).parent / "data" / "processed"


@st.cache_resource(show_spinner="Loading scripts and building the models (first visit only, ~5 s)…")
def get_engine():
    return pc.Engine(DATA_DIR)


eng = get_engine()

EXAMPLES = {
    "Lord of the Rings": ["What if Frodo had given the Ring to Gollum at Mount Doom willingly?",
                          "What if Boromir had survived the attack at Amon Hen?",
                          "What if Gandalf had not fallen on the bridge in Moria?",
                          "What if Aragorn had refused to take the Paths of the Dead?"],
    "Star Wars": ["What if Luke had refused to leave Tatooine with Obi-Wan?",
                  "What if Han Solo had not returned to help in the Death Star trench?",
                  "What if Darth Vader had not told Luke he was his father?",
                  "What if R2-D2 had been destroyed before delivering Leia's message?"],
}


def secret_key():
    try:
        return st.secrets.get("POLLINATIONS_API_KEY", "")
    except Exception:
        return os.environ.get("POLLINATIONS_API_KEY", "")


# ------------------------------------------------------------------------------------------------ sidebar
with st.sidebar:
    st.title("🎬 PlotTwist")
    st.caption("Catch up on a film franchise in minutes: comic recap, character map and a grounded “What if?” simulator.")
    fr = st.radio("Franchise", eng.franchises, key="franchise")
    use_ai = st.checkbox("Use free external AI services (artwork + LLM)", value=True, key="use_ai",
                         help="Optional extras. The scene picking, comic layout and retrieval always run on our own algorithms.")
    api_key = st.text_input("Pollinations API key (optional)", type="password", key="api_key", value=secret_key(),
                            help="Not needed. A key only raises the rate limits. It is never stored.")
    with st.expander("How to use", expanded=False):
        st.markdown(
            "1. **Pick a franchise** above.\n"
            "2. **Catch me up:** choose the film you are about to watch and press *Generate*. You get a comic recap of the earlier films.\n"
            "3. **Characters:** pick anyone to see their importance, co-stars and where they appear.\n"
            "4. **What if?:** type a “what if” question. We retrieve the real scenes, then (optionally) an AI writes 3 comic beats grounded in them.")
    st.caption("Scripts are used for a non-commercial university project. Nothing you type is stored.")

tab_catchup, tab_chars, tab_whatif, tab_about = st.tabs(["🎬 Catch me up", "👥 Characters", "🔮 What if?", "ℹ️ About & evaluation"])

# ------------------------------------------------------------------------------------------------ tab 1: catch me up
with tab_catchup:
    st.subheader("Comic catch-up")
    films = eng.films(fr)
    c1, c2 = st.columns([2, 1])
    target = c1.selectbox("I'm about to watch…", films[1:], index=len(films) - 2, key="target",
                          help="We summarise every film before this one.")
    preset = c2.selectbox("Scene-picking model", list(pc.PRESETS), key="preset")
    prior = films[:films.index(target)]
    with st.expander("Advanced settings"):
        K = st.slider("Key scenes considered per film", 6, 24, 12, key="K")
        spf = st.slider("Scenes turned into comic panels per film", 2, 6, 4, key="spf")
        use_art = st.checkbox("Add AI artwork to the first panels (needs internet, slow)", key="use_art", disabled=not use_ai)
        n_art = st.slider("Panels with AI artwork", 1, 6, 3, key="n_art", disabled=not (use_ai and use_art))

    if st.button("Generate my catch-up", type="primary", key="go_catchup"):
        t0 = time.perf_counter()
        w, lam = pc.PRESETS[preset]
        panels, table, recap = eng.catchup(prior, w, lam, K, spf)
        t_select = time.perf_counter() - t0
        arts = {}
        for p in panels:                                                  # pre-made artwork shipped in data/art_cache (instant, no internet)
            hit = pc.cached_art(p["image_prompt"])
            if hit is not None:
                arts[p["panel_id"]] = hit
        n_shipped = len(arts)
        if use_ai and use_art:                                            # optional live AI art only for panels that have no shipped art
            todo = [p for p in panels[:n_art] if p["panel_id"] not in arts]
            if todo:
                bar = st.progress(0.0, text="Asking the image service for artwork…")
                got = 0
                for n, p in enumerate(todo):
                    art = pc.fetch_art(p["image_prompt"], api_key)
                    if art is not None:
                        arts[p["panel_id"]] = art
                        got += 1
                    bar.progress((n + 1) / len(todo), text=f"Artwork {n + 1}/{len(todo)}")
                    if not api_key and n < len(todo) - 1:
                        time.sleep(15)                                    # the key-less free tier is rate limited
                bar.empty()
                if not got:
                    st.warning("The image service did not answer, so the built-in comic art is shown for those panels.")
        pages = eng.compose_pages(panels, arts, title=f"Before {target}")
        st.session_state["catchup"] = dict(franchise=fr, target=target, panels=panels, table=table, recap=recap, pages=pages, prior=prior,
                                           seconds=time.perf_counter() - t0, select_ms=t_select * 1000, ai_art=len(arts), shipped=n_shipped)

    res = st.session_state.get("catchup")
    if res and res["franchise"] == fr:
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Films summarised", len(res["prior"]))
        m2.metric("Key scenes", len(res["table"]))
        m3.metric("Comic panels", len(res["panels"]))
        m4.metric("Generated in", f"{res['seconds']:.1f} s", help=f"scene selection took {res['select_ms']:.0f} ms")

        st.markdown("#### Story so far")
        for movie, bullets in res["recap"].items():
            st.markdown(f"**{movie}**")
            st.markdown("\n".join("- " + b for b in bullets))
        if use_ai and st.button("✨ Polish the recap with AI", key="polish"):
            with st.spinner("Writing…"):
                txt = pc.polish_recap(res["recap"], api_key)
            if txt:
                st.info(txt)
            else:
                st.warning("The AI service is not reachable right now. The recap above is the algorithm's own output.")

        st.markdown("#### Comic pages")
        st.caption(f"{res['shipped']} of {len(res['panels'])} panels use pre-made artwork; the rest use the built-in comic art." if res["shipped"] else "Built-in comic art (no internet needed).")
        for pg in res["pages"]:
            st.image(pg, width="stretch")
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as z:
            for k, pg in enumerate(res["pages"], 1):
                b = io.BytesIO()
                pg.save(b, "PNG")
                z.writestr(f"plottwist_page_{k}.png", b.getvalue())
        d1, d2 = st.columns(2)
        d1.download_button("⬇️ Download pages (PNG zip)", buf.getvalue(), "plottwist_comic.zip", "application/zip", key="dl_zip")
        d2.download_button("⬇️ Download panel data (JSON)", json.dumps(res["panels"], indent=1), "plottwist_panels.json", "application/json", key="dl_json")

        st.markdown("#### Who's who in these films")
        st.dataframe(eng.whos_who(res["prior"]), hide_index=True, width="stretch")
        st.markdown("#### Why these scenes?")
        st.caption("Each scene gets a score from 6 features (main characters, how central it is, action, new characters, length, story position). "
                   "The two strongest reasons are shown.")
        st.dataframe(res["table"], hide_index=True, width="stretch")
    else:
        st.info("Pick the film you are about to watch and press **Generate my catch-up**.")

# ------------------------------------------------------------------------------------------------ tab 2: characters
with tab_chars:
    st.subheader("Character explorer")
    names = eng.top_characters(fr, 40)
    who = st.selectbox("Pick a character", names, format_func=str.title, key="char")
    card = eng.character_card(fr, who)
    a, b, c, d = st.columns(4)
    a.metric("Importance rank", f"#{card['rank']} of {card['of']}")
    b.metric("Dialogue lines", card["lines"])
    c.metric("Films with dialogue", card["films"])
    d.metric("Story group", f"#{card['community'] + 1}", help="characters that interact a lot form a group (community detection)")
    left, right = st.columns(2)
    with left:
        st.markdown("**Dialogue lines per film**")
        st.bar_chart(card["per_film"])
        st.markdown("**Most often in scenes with**")
        st.dataframe(card["neighbours"].assign(**{"co-star": card["neighbours"]["co-star"].str.title()}), hide_index=True, width="stretch")
    with right:
        st.markdown("**Where they appear in each film**")
        st.plotly_chart(eng.timeline_figure(fr, who), width="stretch")
    st.markdown(f"**{who.title()} and their closest co-stars** (bigger = more important, colour = story group; hover for details)")
    st.plotly_chart(eng.network_figure(fr, focus=who, n=12), width="stretch")
    with st.expander("Whole-franchise network (top 20)"):
        st.plotly_chart(eng.network_figure(fr, n=20), width="stretch")

# ------------------------------------------------------------------------------------------------ tab 3: what if
with tab_whatif:
    st.subheader("“What if?” simulator (retrieval-grounded)")
    st.caption("We first **retrieve the real scenes** most related to your question (TF-IDF search over all scripts). "
               "An AI may then write 3 comic beats from those scenes only; an automatic check enforces the rules (3 panels, ≤120 words, only characters from the scenes).")
    ex = st.selectbox("Try an example…", [""] + EXAMPLES[fr], key="ex")
    q = st.text_input("…or write your own", value=ex, key="q", placeholder="What if Gandalf had not fallen in Moria?")
    k = st.slider("Scenes to retrieve", 1, 5, 3, key="k_ret")
    compare = st.checkbox("Also show the answer WITHOUT retrieval (baseline)", key="compare", disabled=not use_ai)
    if st.button("Ask", type="primary", key="ask") and q.strip():
        t0 = time.perf_counter()
        res = eng.what_if(q, fr, k, True, api_key) if use_ai else eng.what_if(q, fr, k, True, api_key, llm=lambda m: None)
        base = eng.what_if(q, fr, k, False, api_key, max_tries=1) if (use_ai and compare) else None
        st.session_state["whatif"] = dict(res=res, base=base, seconds=time.perf_counter() - t0, franchise=fr)
    w = st.session_state.get("whatif")
    if w and w["franchise"] == fr:
        res = w["res"]
        st.markdown(f"**Retrieved scenes** (done in {w['seconds']:.1f} s including the AI call)")
        for r in res["context"].itertuples():
            with st.expander(f"{r.movie} — {r.label[:60]}  (similarity {r.similarity:.2f})"):
                st.write(pc.fix_text(pc.clip(r.text, 90)))
        if res["answer"]:
            ok = not res["problems"]
            st.markdown("**Answer (grounded in the scenes above)**")
            st.success(res["answer"]) if ok else st.warning(res["answer"])
            st.caption(("✅ passed the rule check" if ok else "⚠️ rule check: " + "; ".join(res["problems"])) +
                       f" · attempts: {len(res['attempts'])}")
        else:
            st.info("AI writing is off or the service is unreachable, so only the retrieval part ran. The prompt that would be sent is below.")
            with st.expander("Prompt that would be sent to the AI"):
                st.code(res["messages"][1]["content"])
        if w["base"] is not None:
            st.markdown("**Baseline: same question, no retrieval**")
            if w["base"]["answer"]:
                st.write(w["base"]["answer"])
            else:
                st.caption("No baseline answer available.")

# ------------------------------------------------------------------------------------------------ tab 4: about
with tab_about:
    s = eng.stats()
    st.subheader("How it works")
    st.markdown(
        "**Our algorithms do the heavy lifting; AI only supports them.**\n\n"
        "1. **Script processing** (Phase 2): scripts → scenes, speakers, dialogue.\n"
        "2. **Character graph:** who speaks in the same scene → PageRank, betweenness and community detection.\n"
        "3. **Key-scene model:** each scene is scored on 6 features (including TextRank) and 12 scenes per film are picked with MMR (reduces repetition) plus one scene per fifth of the film.\n"
        "4. **Comic generator:** rules turn each key scene into establishing / action / dialogue panels; our layout engine draws the pages.\n"
        "5. **Retrieval (RAG):** unigram TF-IDF search; a strict system prompt and an automatic rule check keep the LLM grounded.")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Films", s["films"]); c2.metric("Scenes", f"{s['scenes']:,}"); c3.metric("Dialogue lines", f"{s['dialogue_lines']:,}"); c4.metric("Characters", s["characters"])
    st.subheader("Measured quality (Deliverable 4)")
    st.caption("49 story-critical events written by us (e.g. “Alderaan is destroyed”). Recall = share of events inside the 12 scenes chosen per film.")
    st.dataframe(pd.DataFrame({"Method": ["PlotTwist – recommended model (tuned on all 49 events: in-sample)", "Longest scenes (baseline)",
                                          "PlotTwist – recommended model (leave-one-film-out estimate)", "PlotTwist – Phase 3 model",
                                          "Evenly spaced scenes", "Random scenes"],
                               "Event recall": [0.694, 0.633, 0.612, 0.449, 0.265, 0.254]}), hide_index=True, width="stretch")
    st.markdown(
        "- **Honest reading:** the fair estimate for a new film is the leave-one-film-out number (0.61), which is about level with simply choosing the longest scenes "
        "(difference within the margin of error); keyword matching also favours long scenes, so we do not claim it is better.\n"
        "- **Retrieval** (unigram TF-IDF): the right scene is in the top 3 for 65% of event questions.\n"
        "- **RAG vs no RAG** (8 questions): retrieval + strict prompt gave 62.5% rule-compliant answers vs 12.5% without retrieval, and 1.4% invented names vs 18.5% with a lenient prompt.\n"
        "- **Fairness:** women speak 8.2% of all dialogue and 9.2% of dialogue in the chosen scenes (not under-represented). Star Wars recall is lower than Lord of the Rings.")
    st.subheader("Limitations")
    st.markdown("- Scripts are early drafts, so some famous scenes and lines are missing.\n- Only two franchises (6 films).\n"
                "- AI artwork is not consistent between panels, and the free AI services can be slow or unavailable.")
