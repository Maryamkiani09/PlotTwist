"""PlotTwist — catch up on a film franchise in minutes: comic recap, character map and a "What if?" simulator.

Run locally:   streamlit run app.py
"""
import io
import json
import os
import time
import zipfile
from pathlib import Path

import streamlit as st

import plottwist_core as pc

st.set_page_config(
    page_title="PlotTwist — catch up on any film saga",
    page_icon="🎬",
    layout="wide",
    menu_items={"About": "PlotTwist turns a film saga into a comic-style recap, a character map and a grounded “What if?” simulator."},
)
DATA_DIR = Path(__file__).parent / "data" / "processed"
cached_art = getattr(pc, "cached_art", lambda prompt: None)          # pre-made artwork (optional, shipped in data/art_cache)

# ---- a little polish: hide Streamlit's default footer/menu, tighten spacing, style the hero
st.markdown(
    """
    <style>
      #MainMenu, footer {visibility: hidden;}
      .block-container {padding-top: 1.4rem; max-width: 1200px;}
      .pt-hero {background: linear-gradient(135deg, #16213e 0%, #0f3460 55%, #e94560 130%); color: #fff; border-radius: 16px;
                padding: 1.4rem 1.8rem; margin-bottom: 1rem;}
      .pt-hero h1 {margin: 0; font-size: 2.1rem; color: #fff;}
      .pt-hero p {margin: .35rem 0 0; font-size: 1.05rem; opacity: .92;}
      .pt-chip {display:inline-block; background: rgba(255,255,255,.16); border-radius: 999px; padding: .15rem .8rem; margin: .6rem .4rem 0 0; font-size: .85rem;}
      .pt-note {font-size: .82rem; color: #6b7280;}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Getting PlotTwist ready (first visit only, a few seconds)…")
def get_engine():
    return pc.Engine(DATA_DIR)


eng = get_engine()

DEFAULT_PRESET = list(pc.PRESETS)[0]
LENGTHS = {"Quick  (≈ 2 scenes per film)": (12, 2), "Standard  (≈ 4 scenes per film)": (12, 4), "Detailed  (≈ 6 scenes per film)": (12, 6)}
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


def build_catchup(fr, target, prior, length_label, use_ai, api_key, live_art=False, n_art=3):
    """everything the 'Catch me up' tab shows, computed live (takes well under a second without live AI art)"""
    t0 = time.perf_counter()
    K, spf = LENGTHS[length_label]
    w, lam = pc.PRESETS[DEFAULT_PRESET]
    panels, table, recap = eng.catchup(prior, w, lam, K, spf)
    t_select = time.perf_counter() - t0
    arts = {}
    for p in panels:                                             # pre-made artwork shipped with the app: instant, no internet
        hit = cached_art(p["image_prompt"])
        if hit is not None:
            arts[p["panel_id"]] = hit
    shipped = len(arts)
    if use_ai and live_art:                                      # optional live AI art for panels that have none
        todo = [p for p in panels[:n_art] if p["panel_id"] not in arts]
        if todo:
            bar = st.progress(0.0, text="Asking the image service for artwork…")
            for n, p in enumerate(todo):
                art = pc.fetch_art(p["image_prompt"], api_key)
                if art is not None:
                    arts[p["panel_id"]] = art
                bar.progress((n + 1) / len(todo), text=f"Artwork {n + 1} of {len(todo)}")
                if not api_key and n < len(todo) - 1:
                    time.sleep(15)                               # the key-less free tier is rate limited
            bar.empty()
    pages = eng.compose_pages(panels, arts, title=f"Before {target}")
    return dict(franchise=fr, target=target, length=length_label, panels=panels, table=table, recap=recap, pages=pages, prior=prior,
                seconds=time.perf_counter() - t0, select_ms=t_select * 1000, ai_art=len(arts), shipped=shipped)


# ------------------------------------------------------------------------------------------------ header
st.markdown(
    """
    <div class="pt-hero">
      <h1>🎬 PlotTwist</h1>
      <p>Skipped the earlier films? Get a comic-style recap, meet the characters, and ask “what if?” — in under a minute.</p>
      <span class="pt-chip">📖 Comic recap</span><span class="pt-chip">👥 Character map</span><span class="pt-chip">🔮 “What if?” stories</span>
    </div>
    """,
    unsafe_allow_html=True,
)

fr = st.radio("Pick a saga", eng.franchises, key="franchise", horizontal=True)

with st.sidebar:
    st.header("Settings")
    use_ai = st.checkbox("AI extras (artwork & storytelling)", value=True, key="use_ai",
                         help="Optional. Turn off to use only the built-in comic art and the scene search.")
    with st.expander("Advanced"):
        api_key = st.text_input("Image/LLM service key (optional)", type="password", key="api_key", value=secret_key(),
                                help="Not needed. A key only raises the free service's rate limits. It is never stored.")
    st.divider()
    st.caption("PlotTwist is a fan-made, non-commercial project and is not affiliated with the studios or rights holders of these films. "
               "Short excerpts are shown for commentary and study.")
    st.caption("Nothing you type is stored.")

tab_catchup, tab_chars, tab_whatif, tab_about = st.tabs(["🎬 Catch me up", "👥 Characters", "🔮 What if?", "ℹ️ About"])

# ------------------------------------------------------------------------------------------------ tab 1: catch me up
with tab_catchup:
    films = eng.films(fr)
    c1, c2 = st.columns([2, 1])
    target = c1.selectbox("I'm about to watch…", films[1:], index=len(films) - 2, key="target",
                          help="We recap every film that comes before this one.")
    length_label = c2.selectbox("Recap length", list(LENGTHS), index=1, key="length")
    prior = films[:films.index(target)]
    with st.expander("More options"):
        use_art = st.checkbox("Paint extra panels with live AI artwork (slower)", key="use_art", disabled=not use_ai,
                              help="Most panels already ship with artwork. This asks a free image service for panels that don't.")
        n_art = st.slider("How many extra panels", 1, 6, 3, key="n_art", disabled=not (use_ai and use_art))

    go = st.button("Create my catch-up", type="primary", key="go_catchup")
    res = st.session_state.get("catchup")
    stale = (not res) or res["franchise"] != fr or res["target"] != target or res["length"] != length_label
    if go or stale:                                              # a result appears right away on first visit and whenever the choices change
        with st.spinner("Drawing your comic…"):
            st.session_state["catchup"] = build_catchup(fr, target, prior, length_label, use_ai, api_key, live_art=bool(go and use_ai and use_art), n_art=n_art)
    res = st.session_state.get("catchup")

    if res and res["franchise"] == fr:
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Films recapped", len(res["prior"]))
        m2.metric("Key scenes", len(res["table"]))
        m3.metric("Comic panels", len(res["panels"]))
        m4.metric("Made in", f"{res['seconds']:.1f} s")

        st.subheader(f"The story so far, before {res['target']}")
        for movie, bullets in res["recap"].items():
            with st.expander(movie, expanded=True):
                st.markdown("\n".join("- " + b for b in bullets))
        if use_ai and st.button("✨ Rewrite this as a short story", key="polish"):
            with st.spinner("Writing…"):
                txt = pc.polish_recap(res["recap"], api_key)
            if txt:
                st.info(txt)
            else:
                st.warning("The storytelling service is busy right now. The recap above is still complete — try again in a moment.")

        st.subheader("Your comic")
        for pg in res["pages"]:
            st.image(pg, width="stretch")
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as z:
            for k, pg in enumerate(res["pages"], 1):
                b = io.BytesIO()
                pg.save(b, "PNG")
                z.writestr(f"plottwist_page_{k}.png", b.getvalue())
        d1, d2 = st.columns(2)
        d1.download_button("⬇️ Download the comic (PNG)", buf.getvalue(), "plottwist_comic.zip", "application/zip", key="dl_zip")
        d2.download_button("⬇️ Download panel data (JSON)", json.dumps(res["panels"], indent=1), "plottwist_panels.json", "application/json", key="dl_json")

        st.subheader("Who's who")
        st.dataframe(eng.whos_who(res["prior"]), hide_index=True, width="stretch")
        with st.expander("How were these scenes chosen?"):
            st.caption("Every scene is scored on how many main characters it has, how central it is to the story, its action, whether it introduces "
                       "characters, its length and where it sits in the film. The best ones are picked, spread across the whole film. "
                       "The two strongest reasons for each scene are shown.")
            st.dataframe(res["table"].rename(columns={"film": "Film", "at": "Position in film", "heading": "Scene", "characters": "Characters",
                                                      "score": "Score", "why": "Why it was picked"}).drop(columns=["scene"]),
                         hide_index=True, width="stretch")

# ------------------------------------------------------------------------------------------------ tab 2: characters
with tab_chars:
    names = eng.top_characters(fr, 40)
    who = st.selectbox("Who do you want to know about?", names, format_func=str.title, key="char")
    card = eng.character_card(fr, who)
    st.subheader(who.title())
    st.caption(f"#{card['rank']} most important character in this saga · speaks in {card['films']} of {len(eng.films(fr))} films · {card['lines']} lines of dialogue")
    a, b, c, d = st.columns(4)
    a.metric("Importance rank", f"#{card['rank']} of {card['of']}")
    b.metric("Lines of dialogue", card["lines"])
    c.metric("Films", f"{card['films']} of {len(eng.films(fr))}")
    d.metric("Friend group", f"#{card['community'] + 1}", help="Characters who share lots of scenes form a group.")
    left, right = st.columns(2)
    with left:
        st.markdown("**Lines per film**")
        st.bar_chart(card["per_film"])
        st.markdown("**Most often in scenes with**")
        st.dataframe(card["neighbours"].assign(**{"co-star": card["neighbours"]["co-star"].str.title()}).rename(columns={"co-star": "Character", "shared scenes": "Shared scenes"}),
                     hide_index=True, width="stretch")
    with right:
        st.markdown("**Where they appear in each film**")
        st.plotly_chart(eng.timeline_figure(fr, who), width="stretch")
    st.markdown(f"**{who.title()}'s circle** — bigger = more important, colour = friend group, hover for details")
    st.plotly_chart(eng.network_figure(fr, focus=who, n=12), width="stretch")
    with st.expander("See the whole saga's network"):
        st.plotly_chart(eng.network_figure(fr, n=20), width="stretch")

# ------------------------------------------------------------------------------------------------ tab 3: what if
with tab_whatif:
    st.subheader("What if the story had gone differently?")
    st.caption("PlotTwist first finds the real scenes closest to your idea, then (with AI extras on) writes three comic beats based only on them.")
    ex = st.selectbox("Try an idea…", [""] + EXAMPLES[fr], key="ex")
    q = st.text_input("…or write your own", value=ex, key="q", placeholder="What if Gandalf had not fallen in Moria?")
    k = st.slider("Scenes to base it on", 1, 5, 3, key="k_ret")
    if st.button("Tell me", type="primary", key="ask") and q.strip():
        t0 = time.perf_counter()
        with st.spinner("Searching the scripts…"):
            res_w = eng.what_if(q, fr, k, True, api_key) if use_ai else eng.what_if(q, fr, k, True, api_key, llm=lambda m: None)
        st.session_state["whatif"] = dict(res=res_w, base=None, seconds=time.perf_counter() - t0, franchise=fr)
    w = st.session_state.get("whatif")
    if w and w["franchise"] == fr:
        res_w = w["res"]
        if res_w["answer"]:
            st.markdown("#### Your alternate story")
            if not res_w["problems"]:
                st.success(res_w["answer"])
            else:
                st.warning(res_w["answer"])
            st.caption("Checked against the scenes below." if not res_w["problems"] else "Heads up: this one drifted a little from the scenes below.")
        else:
            st.info("Storytelling is switched off or busy, so here are the real scenes that match your idea.")
        st.markdown("#### Scenes it's based on")
        for r in res_w["context"].itertuples():
            with st.expander(f"{r.movie} — {r.label[:60]}  ·  match {r.similarity:.0%}"):
                st.write(pc.fix_text(pc.clip(r.text, 90)))

# ------------------------------------------------------------------------------------------------ tab 4: about
with tab_about:
    s = eng.stats()
    st.subheader("What is PlotTwist?")
    st.markdown("PlotTwist helps you jump into a film saga without rewatching everything. Pick the film you're about to watch and it builds a comic-style recap "
                "of the earlier ones, shows you who the characters are and how they connect, and lets you explore “what if?” ideas grounded in the real scripts.")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Films", s["films"]); c2.metric("Scenes read", f"{s['scenes']:,}"); c3.metric("Lines of dialogue", f"{s['dialogue_lines']:,}"); c4.metric("Characters", s["characters"])
    st.subheader("How it works")
    st.markdown(
        "1. **We read the scripts** and split them into scenes, speakers and dialogue.\n"
        "2. **We map the characters:** who shares scenes with whom, and who matters most.\n"
        "3. **We pick the key scenes** of each film, spread across the whole story.\n"
        "4. **We draw the comic:** each key scene becomes an establishing shot, an action shot and a close-up with a speech bubble.\n"
        "5. **“What if?”** searches the scripts for the closest real scenes; an AI may then write a short alternate story from them.")
    st.subheader("Good to know")
    st.markdown("- The scripts are early drafts, so a few famous scenes or lines may be missing or worded differently from the final films.\n"
                "- PlotTwist currently covers *Lord of the Rings* and the *Star Wars* original trilogy.\n"
                "- AI-painted panels can look different from panel to panel, and the free AI services are sometimes slow. Everything else works without them.\n"
                "- Film titles, characters and scripts belong to their respective owners. PlotTwist is a fan-made, non-commercial project.")
