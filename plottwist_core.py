"""
PlotTwist core -- every algorithm behind the web app (no Streamlit imports, so it also runs in a notebook / tests).

Pipeline:  Phase-2 dataset  ->  character graph  ->  scene scoring + selection  ->  comic panels  ->  comic pages
                            ->  TF-IDF retrieval  ->  "What If?" (RAG)  [LLM and image API are optional extras]
"""
import hashlib
import io
import json
import math
import random
import re
import urllib.parse
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
import requests
from matplotlib import font_manager
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from scipy.stats import rankdata
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

SEED = 42
FEATS = ["char", "tr", "act", "new", "len", "pos"]
FEATURE_WORDS = {"char": "main characters", "tr": "central to the film's story", "act": "high action", "new": "introduces characters",
                 "len": "substantial scene", "pos": "story turning point"}

# weight presets  (see Deliverable 3 / 4):  v2 was re-tuned on 49 gold story events with leave-one-film-out validation
PRESETS = {
    "Recommended (tuned on story events)": (np.array([0.0142, 0.3467, 0.0343, 0.0326, 0.5676, 0.0046]), 0.5),
    "Phase 3 model (tuned on proxy score)": (np.array([0.0258, 0.2705, 0.1999, 0.3128, 0.1001, 0.0909]), 0.5),
    "Equal weights": (np.ones(6) / 6, 0.7),
}

ACTION_WORDS = set("""kill kills killed die dies died dead death attack attacks attacked fire fires fired shoot shoots shot blast blasts
explode explodes explosion destroy destroyed crash crashes battle fight fights fought sword blade run runs chase chases escape escapes
scream screams falls fall flees leaps jumps struggle grabs strikes laser lightsaber wounded slain captured betray betrays""".split())
STYLE = "comic book panel, bold ink outlines, halftone shading, dramatic lighting, vivid colours, no text, no speech bubbles"
FIGHT = re.compile(r"\b(attack|fight|shoot|fire|blast|explod|destroy|crash|chase|escape|sword|blade|laser|battle|kill|strike|leap|jump)\w*", re.I)
LOOK = re.compile(r"\b(look|watch|stare|gaze|glance|notice|see|sees)\w*", re.I)
TIMES = ("DAY", "NIGHT", "DAWN", "DUSK", "MORNING", "EVENING", "AFTERNOON", "LATER", "CONTINUOUS", "SUNSET")
SLUG = re.compile(r"^\s*(INT|EXT|I/E)", re.I)
TRANS = re.compile(r"^\s*(CUT TO|DISSOLVE|FADE|SEGMENT)", re.I)

SYSTEM_PROMPT = """You are the "What If?" storyteller of PlotTwist, an app that helps people catch up on film franchises.
RULES
1. Use ONLY the facts in the CONTEXT scenes as canon. Never invent canon events that contradict them.
2. Write the alternate storyline as exactly 3 short comic-panel beats: "Panel 1: ...", "Panel 2: ...", "Panel 3: ...".
3. Start from the user's changed event and follow its consequences for the characters named in the context.
4. Maximum 120 words. No spoilers beyond the supplied context. Keep the tone of the franchise.
5. If the context is not enough to answer, say so in one sentence instead of guessing."""


# ------------------------------------------------------------------------------------------------ small helpers
def pct(x):
    """within-film percentile in [0, 1]"""
    x = np.asarray(x, float)
    return (rankdata(x) - 1) / max(len(x) - 1, 1)


_NAME_FIXES = [(r"Th\ufffdod", "é"), (r"Sm\ufffdag", "é"), (r"Gr\ufffdma", "í"), (r"\ufffdowyn", "É"), (r"\ufffdomer", "É")]


def fix_text(t):
    """repair the broken characters (U+FFFD) that some script files contain: Théoden, Sméagol, Gríma, Éowyn, Éomer, apostrophes"""
    if "\ufffd" not in t:
        return t
    for pat, ch in _NAME_FIXES:
        t = re.sub(pat, lambda m: m.group(0).replace("\ufffd", ch.upper() if m.group(0).isupper() else ch), t, flags=re.I)
    t = re.sub(r"(?<=[A-Za-z])\ufffd(?=(?:s|t|re|ll|ve|d|m)\b)", "'", t)
    t = re.sub(r"(?<=s)\ufffd(?=\s)", "'", t)                        # Legolas' eyes
    return t.replace("\ufffd", "")


def clip(t, n):
    w = t.split()
    cut = " ".join(w[:n])
    return (cut.rstrip(".…") + "…") if len(w) > n else cut


def textrank(S, d=0.85, iters=60):
    A = S.copy()
    np.fill_diagonal(A, 0)
    A[A < 0.05] = 0
    rs = A.sum(1, keepdims=True)
    rs[rs == 0] = 1
    M = A / rs
    r = np.full(len(A), 1 / len(A))
    for _ in range(iters):
        r = (1 - d) / len(A) + d * M.T @ r
    return r


def position_prior(pos, peaks=(0.12, 0.50, 0.75, 0.92), sigma=0.04):
    return np.max([np.exp(-((pos - p) ** 2) / (2 * sigma ** 2)) for p in peaks], axis=0)


def parse_heading(h):
    m = re.match(r"\s*(INT\.?/EXT|EXT\.?/INT|INT|EXT)\.?\s*(.*)", h, re.I)
    ie, rest = (m.group(1).upper(), m.group(2)) if m else ("", h)
    parts = [p.strip(" .") for p in re.split(r"\s+-+\s*|\s*-+\s+", rest) if p.strip(" .")]
    tod = parts[-1] if parts and parts[-1].split()[0].upper() in TIMES else ""
    loc = " / ".join(p.title() for p in (parts[:-1] if tod else parts)[:2]) or "Unknown location"
    return ie, loc, tod.title()


# ------------------------------------------------------------------------------------------------ the engine
class Engine:
    """Loads the Phase-2 dataset once and exposes every feature of the app as a fast method."""

    def __init__(self, data_dir="data/processed"):
        self._load(Path(data_dir))
        self._build_graphs()
        self._build_film_contexts()
        self._build_retriever()

    # ---- data -------------------------------------------------------------------------------------------------
    def _smart_case(self, t):
        t = fix_text(t).replace("[", "").replace("]", "")          # stage directions arrive in [brackets]
        names = self._names_title
        out = []
        for w in t.replace("..", "…").split():
            core = re.sub(r"[^A-Za-z']", "", w)
            base = re.sub(r"'S$", "", core)
            if len(core) >= 2 and core.isupper() and core != "I":
                w = w.replace(core, (base.title() + core[len(base):].lower()) if base.title() in names else core.lower())
            out.append(w)
        s = re.sub(r"\s*(?:…|\.{2,})[….]*\s*", "… ", " ".join(out)).strip()
        return s[:1].upper() + s[1:]

    def _load(self, d):
        sc = pd.read_csv(d / "scenes.csv")
        self.lines = pd.read_csv(d / "dialogue_lines.csv")
        self.edges = pd.read_csv(d / "character_edges.csv")
        self.chars = pd.read_csv(d / "characters.csv")
        self._names_title = {c.title() for c in self.chars["character"]}
        sc["speakers"] = sc["speakers"].apply(json.loads)
        sc["action"] = sc["action"].fillna("")
        sc = sc.sort_values(["franchise", "year", "scene_id"]).reset_index(drop=True)
        dlg = self.lines.groupby(["movie", "scene_id"])["text"].apply(" ".join)
        sc["dialogue_text"] = [dlg.get((m, s), "") for m, s in zip(sc["movie"], sc["scene_id"])]
        sc["text"] = (sc["action"] + " " + sc["dialogue_text"]).str.strip()
        n = sc.groupby("movie")["scene_id"].transform("count")
        sc["pos"] = sc.groupby("movie").cumcount() / (n - 1).clip(lower=1)

        def make_label(h, a):
            if SLUG.match(h):
                return h
            if h.startswith("["):
                return "Scene: " + self._smart_case(h.strip("[]. "))[:60]
            return "Scene: " + " ".join(self._smart_case(a).split()[:7])

        sc["label"] = [make_label(h, a) for h, a in zip(sc["heading"], sc["action"])]
        sc["eligible"] = (sc["scene_source"] != "window") & (~sc["heading"].str.match(TRANS)) & (sc["n_words"] >= 25) & \
                         (sc["heading"].str.match(SLUG) | (sc["dialogue_lines"] >= 1))
        title_page = (sc["pos"] < 0.02) & (sc["heading"] + " " + sc["action"]).str.contains(
            r"title:|written by|screenplay|revision|copyright|draft", case=False, regex=True)
        sc["eligible"] &= ~title_page                      # a title page is not a story scene
        self.name_re = {}
        for r in self.chars[self.chars["dialogue_lines"] >= 5].itertuples():
            if len(r.character) >= 3:
                self.name_re[(r.franchise, r.character)] = re.compile(r"\b(?:%s|%s)\b" % (re.escape(r.character.title()), re.escape(r.character.upper())))

        def present(row):
            ps = set(row.speakers)
            for (fr, c), rx in self.name_re.items():
                if fr == row.franchise and rx.search(row.action):
                    ps.add(c)
            return ps

        sc["present"] = [present(r) for r in sc.itertuples()]
        self.scenes = sc
        self.film_order = sc.drop_duplicates("movie")[["franchise", "movie", "year"]].reset_index(drop=True)
        self.franchises = list(self.film_order["franchise"].unique())

    def films(self, franchise):
        return list(self.film_order[self.film_order.franchise == franchise]["movie"])

    # ---- character graph ----------------------------------------------------------------------------------------
    def _build_graphs(self):
        self.graphs, self.importance, self.comm_of, self.graph_tables = {}, {}, {}, {}
        for fr, e in self.edges.groupby("franchise"):
            G = nx.Graph()
            for r in e.itertuples():
                G.add_edge(r.character_1, r.character_2, weight=r.weight, dist=1.0 / r.weight)
            pr = nx.pagerank(G, weight="weight")
            bt = nx.betweenness_centrality(G, weight="dist")
            wdeg = dict(G.degree(weight="weight"))
            comms = list(nx.community.greedy_modularity_communities(G, weight="weight"))
            self.comm_of[fr] = {c: i for i, com in enumerate(comms) for c in com}
            ch = self.chars[self.chars["franchise"] == fr].set_index("character")
            share = (ch["dialogue_lines"] / ch["dialogue_lines"].sum()).to_dict()
            pr_n = {c: pr.get(c, 0) / max(pr.values()) for c in ch.index}
            ls_n = {c: share[c] / max(share.values()) for c in ch.index}
            self.importance[fr] = {c: 0.5 * pr_n[c] + 0.5 * ls_n[c] for c in ch.index}
            t = pd.DataFrame({"importance": pd.Series(self.importance[fr]), "pagerank": pd.Series(pr), "betweenness": pd.Series(bt),
                              "weighted_degree": pd.Series(wdeg), "community": pd.Series(self.comm_of[fr]),
                              "dialogue_lines": ch["dialogue_lines"], "films": ch["films"]}).dropna(subset=["importance"])
            self.graph_tables[fr] = t.sort_values("importance", ascending=False)
            self.graphs[fr] = G
        self.IMP = {c: v for fr in self.importance for c, v in self.importance[fr].items()}

    # ---- scene features --------------------------------------------------------------------------------------------
    def _build_film_contexts(self):
        self.ctx = {}
        for movie, g in self.scenes.groupby("movie", sort=False):
            g = g.reset_index(drop=True)
            fr = g.franchise[0]
            vec = TfidfVectorizer(stop_words="english", token_pattern=r"(?u)\b[A-Za-z]{3,}\b", min_df=2, max_df=0.6, sublinear_tf=True)
            X = vec.fit_transform(g["text"])
            S = cosine_similarity(X)
            words = g["n_words"].clip(lower=1).values
            act = [(sum(w.lower() in ACTION_WORDS for w in re.findall(r"[A-Za-z]+", a)) / max(len(a.split()), 1) * 100) +
                   0.5 * d.count("!") / max(len(d.split()), 1) * 100 for a, d in zip(g["action"], g["dialogue_text"])]
            core = set(self.graph_tables[fr].head(20).index)
            seen, new = set(), []
            for ps in g["present"]:
                fresh = [c for c in ps if c in core and c not in seen]
                new.append(sum(self.IMP[c] for c in fresh))
                seen |= set(fresh)
            F = np.column_stack([pct([sum(self.IMP.get(c, 0) for c in ps) for ps in g["present"]]), pct(textrank(S)), pct(act),
                                 pct(new), pct(np.log1p(words)), position_prior(g["pos"].values)])
            self.ctx[movie] = dict(df=g, S=S, F=F, elig=g["eligible"].values, words=words, franchise=fr)

    def auto_k(self, movie, frac=0.06, lo=8, hi=20):
        """summary length that scales with the number of usable scenes (6%, clipped to 8..20)"""
        return int(np.clip(round(frac * int(self.ctx[movie]["elig"].sum())), lo, hi))

    def select(self, movie, w, K=12, lam=0.5, bins=5):
        """key-scene selection: score -> best scene per fifth of the film (timeline quota) -> MMR fill. Returns scene positions."""
        c = self.ctx[movie]
        n = len(c["df"])
        score = c["F"] @ np.asarray(w, float)
        score = (score - score.min()) / (score.max() - score.min() + 1e-9)
        score = np.where(c["elig"], score, -1.0)
        chosen = []
        for b in range(bins):
            lo, hi = int(b * n / bins), int((b + 1) * n / bins)
            chosen.append(lo + int(np.argmax(score[lo:hi])))
        while len(chosen) < min(K, int(c["elig"].sum())):
            cand = [i for i in range(n) if i not in chosen and c["elig"][i]]
            mmr = lam * score[cand] - (1 - lam) * c["S"][np.ix_(cand, chosen)].max(1)
            chosen.append(cand[int(np.argmax(mmr))])
        return sorted(chosen)

    def explain(self, movie, idx, w):
        """why was each scene chosen? -> table with score and the two strongest reasons"""
        c = self.ctx[movie]
        g = c["df"]
        w = np.asarray(w, float)
        contrib = c["F"] * w
        score = c["F"] @ w
        score = (score - score.min()) / (score.max() - score.min() + 1e-9)
        rows = []
        for i in idx:
            top = [FEATS[j] for j in np.argsort(-contrib[i])[:2] if contrib[i][j] > 0]
            rows.append({"film": movie, "scene": g["scene_id"][i], "at": f"{g['pos'][i]:.0%}", "heading": g["label"][i][:70],
                         "characters": ", ".join(c_.title() for c_ in sorted(g["present"][i], key=lambda x: -self.IMP.get(x, 0))[:4]),
                         "score": round(float(score[i]), 2), "why": " + ".join(FEATURE_WORDS[f] for f in top)})
        return pd.DataFrame(rows)

    # ---- comic panels ----------------------------------------------------------------------------------------------
    def best_action_sentence(self, action, fr):
        sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", action) if len(s.split()) >= 4]
        if not sents:
            return ""

        def sc(s):
            n = len(s.split())
            return 2 * len(FIGHT.findall(s)) + sum(self.IMP.get(c, 0) for (f, c), rx in self.name_re.items() if f == fr and rx.search(s)) + (1 if 8 <= n <= 25 else 0)

        return max(sents, key=sc)

    def best_line(self, movie, scene_id):
        sub = self.lines[(self.lines["movie"] == movie) & (self.lines["scene_id"] == scene_id) & (~self.lines["low_confidence"])]
        if sub.empty:
            return None

        def sc(r):
            n = r.n_words
            return self.IMP.get(r.character, 0.05) * (1.0 if 4 <= n <= 18 else 0.5) + 0.3 * ("!" in r.text or "?" in r.text)

        r = max(sub.itertuples(), key=sc)
        return r.character, fix_text(clip(r.text, 18))

    def panels_for_scene(self, movie, i, panel_start=1):
        g = self.ctx[movie]["df"]
        r = g.iloc[i]
        fr = r.franchise
        ie, loc, tod = parse_heading(r.heading) if SLUG.match(r.heading) else ("", " ".join(self._smart_case(r.action).split()[:4]) or "Unknown location", "")
        chars_here = sorted(r.present, key=lambda c: -self.IMP.get(c, 0))[:3]
        setting = dict(ie=ie, tod=tod.upper(), location=loc)
        desc = f"{'Interior' if ie.startswith('INT') else 'Exterior'}, {tod.lower() or 'time unspecified'}"
        out = [dict(shot="wide establishing shot", characters=[], caption=(f"{loc} — {tod or ie}" if (tod or ie) else loc), bubble=None, setting=setting,
                    image_prompt=f"wide establishing shot of {loc}, {desc}, {STYLE}")]
        s = self.best_action_sentence(r.action, fr)
        if s:
            shot = "dynamic action shot" if FIGHT.search(s) else ("close-up reaction" if LOOK.search(s) else "medium shot")
            out.append(dict(shot=shot, characters=chars_here, caption=self._smart_case(clip(s, 25)), bubble=None, setting=setting,
                            image_prompt=f"{shot}, {self._smart_case(clip(s, 22))}, {', '.join(c.title() for c in chars_here)}, {STYLE}"))
        bl = self.best_line(movie, r.scene_id)
        if bl:
            spk, txt = bl
            out.append(dict(shot=f"close-up of {spk.title()}", characters=[spk], caption="", bubble=dict(speaker=spk.title(), text=txt), setting=setting,
                            image_prompt=f"close-up portrait of {spk.title()}, expressive face, speaking, {loc}, {STYLE}"))
        for k, p in enumerate(out):
            p.update(panel_id=panel_start + k, movie=movie, scene_id=int(r.scene_id), pos=round(float(r.pos), 3))
        return out

    def catchup(self, films, w, lam=0.5, K=12, scenes_per_film=4):
        """-> (panels, key-scene table, recap dict). Films are summarised in story order."""
        panels, tables, recap = [], [], {}
        for movie in films:
            K_m = self.auto_k(movie) if K in (None, 0) else K
            idx = self.select(movie, w, K=K_m, lam=lam)
            F = self.ctx[movie]["F"] @ np.asarray(w, float)
            chosen = sorted(sorted(idx, key=lambda i: -F[i])[:scenes_per_film])
            tables.append(self.explain(movie, chosen, w))
            recap[movie] = []
            for i in chosen:
                ps = self.panels_for_scene(movie, i, panel_start=len(panels) + 1)
                panels += ps
                g = self.ctx[movie]["df"]
                cap = next((p["caption"] for p in ps if p["shot"] != "wide establishing shot" and p["caption"]), ps[0]["caption"])
                if SLUG.match(g["heading"][i]):
                    _, loc, tod = parse_heading(g["heading"][i])
                    nice = f"{loc} ({tod.lower()})" if tod else loc
                else:
                    nice = g["label"][i][:60]
                recap[movie].append(f"**{nice}** — {cap}")
        return panels, (pd.concat(tables, ignore_index=True) if tables else pd.DataFrame()), recap

    # ---- comic page composer ---------------------------------------------------------------------------------------
    PW, PH, PAD = 760, 560, 18

    @staticmethod
    def _palette(setting):
        t, ie = setting["tod"], setting["ie"]
        if t in ("NIGHT", "DUSK", "EVENING"):
            return (18, 24, 56), (60, 50, 90)
        if t in ("DAWN", "MORNING"):
            return (255, 190, 120), (250, 235, 190)
        if ie.startswith("INT"):
            return (96, 86, 78), (170, 150, 120)
        return (110, 170, 230), (236, 214, 160)

    @staticmethod
    def _gradient(w, h, top, bot):
        a = np.linspace(0, 1, h)[:, None, None]
        arr = (np.array(top) * (1 - a) + np.array(bot) * a).repeat(w, 1).astype(np.uint8)
        return Image.fromarray(arr)

    @staticmethod
    def _wrap(draw, text, font, max_w):
        out, cur = [], ""
        for w in text.split():
            t = (cur + " " + w).strip()
            if draw.textlength(t, font=font) <= max_w:
                cur = t
            else:
                out.append(cur)
                cur = w
        return out + ([cur] if cur else [])

    @staticmethod
    def _figure(d, cx, base, h, col=(12, 12, 24, 235), rim=(255, 255, 255, 70)):
        """a simple character silhouette: head, shoulders and body (cx = centre x, base = feet y, h = total height)"""
        hr = h * 0.13
        top = base - h
        d.ellipse((cx - hr, top, cx + hr, top + 2 * hr), fill=col, outline=rim, width=2)
        d.polygon([(cx - hr * 0.5, top + 1.9 * hr), (cx + hr * 0.5, top + 1.9 * hr), (cx + hr * 2.1, top + 2.6 * hr), (cx + hr * 1.6, base),
                   (cx - hr * 1.6, base), (cx - hr * 2.1, top + 2.6 * hr)], fill=col, outline=rim)

    def _scene_art(self, p):
        """built-in artwork (no internet): sky or room, sun/moon, stars, mountains, silhouettes, speed lines, halftone, vignette"""
        PW, PH = self.PW, self.PH
        st, shot = p["setting"], p["shot"]
        seed = p["panel_id"] * 31 + p["scene_id"]
        r = random.Random(seed)
        top, bot = self._palette(st)
        im = self._gradient(PW, PH, top, bot).convert("RGBA")
        d = ImageDraw.Draw(im, "RGBA")
        night = st["tod"] in ("NIGHT", "DUSK", "EVENING")
        horizon = int(PH * 0.64)
        if st["ie"].startswith("INT"):                                           # a room: floor, perspective lines, window, pillars
            d.rectangle((0, horizon, PW, PH), fill=(0, 0, 0, 80))
            for k in range(-7, 8):
                d.line((PW / 2 + k * 36, horizon, PW / 2 + k * 200, PH), fill=(0, 0, 0, 50), width=2)
            for k in range(1, 5):
                y = horizon + (PH - horizon) * (k / 4) ** 1.7
                d.line((0, y, PW, y), fill=(0, 0, 0, 45), width=2)
            wx = r.randint(100, PW - 340)
            d.polygon([(wx, 250), (wx + 210, 250), (wx + 330, PH), (wx - 120, PH)], fill=(255, 244, 200, 38))
            d.rectangle((wx, 60, wx + 210, 250), fill=(255, 244, 205, 175), outline=(0, 0, 0, 220), width=6)
            d.line((wx + 105, 60, wx + 105, 250), fill=(0, 0, 0, 220), width=5)
            d.line((wx, 155, wx + 210, 155), fill=(0, 0, 0, 220), width=5)
            for x in (50, PW - 50):
                d.rectangle((x - 20, 0, x + 20, horizon), fill=(0, 0, 0, 85))
        else:                                                                    # outdoors: stars, sun / moon with glow, two mountain ridges, ground
            if night:
                for _ in range(110):
                    x, y, sz = r.randint(0, PW), r.randint(0, int(PH * 0.6)), r.choice((1, 1, 2, 3))
                    d.ellipse((x, y, x + sz, y + sz), fill=(255, 255, 255, r.randint(110, 255)))
            cx, cy, rad = r.randint(110, PW - 110), r.randint(70, 170), r.randint(32, 50)
            glow, core = ((200, 210, 255), (245, 242, 220)) if night else ((255, 230, 150), (255, 250, 220))
            halo = Image.new("RGBA", (PW, PH), (0, 0, 0, 0))
            ImageDraw.Draw(halo).ellipse((cx - rad * 2.6, cy - rad * 2.6, cx + rad * 2.6, cy + rad * 2.6), fill=glow + (130,))
            im.alpha_composite(halo.filter(ImageFilter.GaussianBlur(34)))
            d = ImageDraw.Draw(im, "RGBA")
            d.ellipse((cx - rad, cy - rad, cx + rad, cy + rad), fill=core + (255,))
            for layer, (base, amp, alpha) in enumerate(((0.58, 80, 95), (0.72, 55, 150))):
                pts = [(0, PH)] + [(x, PH * base - amp * math.sin(x / (120 - 35 * layer) + seed % 7 + 2 * layer) - r.randint(0, 20))
                                   for x in range(0, PW + 30, 30)] + [(PW, PH)]
                d.polygon(pts, fill=(8, 10, 26, alpha))
            d.rectangle((0, horizon + 40, PW, PH), fill=(6, 8, 20, 120))
        for y in range(0, PH, 14):                                               # comic halftone dots
            for x in range((y // 14 % 2) * 7, PW, 14):
                d.ellipse((x, y, x + 3, y + 3), fill=(0, 0, 0, 24))
        if shot.startswith("dynamic"):                                           # speed lines + impact burst
            for _ in range(80):
                a = r.uniform(0, 2 * math.pi)
                r0, r1 = r.uniform(130, 210), r.uniform(430, 540)
                d.line((PW / 2 + r0 * math.cos(a), PH / 2 + r0 * math.sin(a) * 0.8, PW / 2 + r1 * math.cos(a), PH / 2 + r1 * math.sin(a) * 0.8),
                       fill=(255, 255, 255, 80), width=r.randint(2, 5))
            pts = [(PW / 2 + (70 if k % 2 == 0 else 36) * math.cos(k * math.pi / 9), PH * 0.30 + (70 if k % 2 == 0 else 36) * math.sin(k * math.pi / 9))
                   for k in range(18)]
            d.polygon(pts, fill=(255, 220, 60, 150), outline=(0, 0, 0, 200))
        n = max(1, len(p["characters"]))
        if shot.startswith("close-up"):
            self._figure(d, PW / 2, PH + 30, PH * 0.98)
        elif shot.startswith("wide"):
            for k in range(r.randint(1, 2)):
                self._figure(d, r.randint(int(PW * 0.2), int(PW * 0.8)), horizon + 70 + 25 * k, 120)
        else:
            gap = PW / (n + 1)
            for k in range(n):
                self._figure(d, gap * (k + 1), PH - 40, PH * (0.62 if n < 3 else 0.52), col=(12, 12, 24, 240 - 25 * k))
        if getattr(self, "_vig", None) is None:                                  # vignette (computed once)
            yy, xx = np.mgrid[0:PH, 0:PW]
            dist = np.sqrt(((xx - PW / 2) / (PW / 2)) ** 2 + ((yy - PH / 2) / (PH / 2)) ** 2)
            self._vig = Image.fromarray((np.clip(dist - 0.55, 0, 1) * 150).astype(np.uint8))
        shade = Image.new("RGBA", (PW, PH), (0, 0, 0, 0))
        shade.putalpha(self._vig)
        return Image.alpha_composite(im, shade).convert("RGB")

    def draw_panel(self, p, art=None):
        PW, PH = self.PW, self.PH
        fp = font_manager.findfont("DejaVu Sans")
        fb = font_manager.findfont(font_manager.FontProperties(family="DejaVu Sans", weight="bold"))
        im = art.resize((PW, PH)) if art is not None else self._scene_art(p)
        d = ImageDraw.Draw(im, "RGBA")
        f_s, f_m, f_b = ImageFont.truetype(fp, 17), ImageFont.truetype(fp, 20), ImageFont.truetype(fb, 18)
        if p["caption"]:
            ls = self._wrap(d, p["caption"], f_m, PW - 90)[:4]
            h = 14 + 25 * len(ls)
            d.rectangle((14, 14, PW - 14, 14 + h), fill=(255, 236, 140, 235), outline=(0, 0, 0), width=3)
            for k, l in enumerate(ls):
                d.text((26, 22 + 25 * k), l, font=f_m, fill=(20, 20, 20))
        if p["characters"]:
            x = 14
            for c in p["characters"][:3]:
                tw = d.textlength(c.title(), font=f_s)
                d.rounded_rectangle((x, PH - 44, x + tw + 20, PH - 14), 8, fill=(20, 20, 20, 220))
                d.text((x + 10, PH - 40), c.title(), font=f_s, fill=(255, 255, 255))
                x += tw + 28
        if p["bubble"]:
            ls = self._wrap(d, p["bubble"]["text"], f_m, PW - 200)[:5]
            bw = max(d.textlength(l, font=f_m) for l in ls) + 40
            bh = 46 + 26 * len(ls)
            x0, y0 = (PW - bw) / 2, PH - bh - 80
            d.rounded_rectangle((x0, y0, x0 + bw, y0 + bh), 26, fill=(255, 255, 255, 245), outline=(0, 0, 0), width=3)
            d.polygon([(PW / 2 - 18, y0 + bh - 2), (PW / 2 + 22, y0 + bh - 2), (PW / 2 - 40, y0 + bh + 40)], fill=(255, 255, 255, 245), outline=(0, 0, 0))
            d.text((x0 + 20, y0 + 10), p["bubble"]["speaker"].upper(), font=f_b, fill=(160, 20, 40))
            for k, l in enumerate(ls):
                d.text((x0 + 20, y0 + 38 + 26 * k), l, font=f_m, fill=(10, 10, 10))
        tag = p["shot"]
        tw = d.textlength(tag, font=f_s)
        d.rectangle((PW - tw - 34, PH - 44, PW - 14, PH - 14), fill=(233, 69, 96, 235))
        d.text((PW - tw - 24, PH - 40), tag, font=f_s, fill=(255, 255, 255))
        d.rectangle((0, 0, PW - 1, PH - 1), outline=(0, 0, 0), width=6)
        return im

    def compose_pages(self, panels, arts=None, cols=2, rows=3, title=""):
        PW, PH, PAD = self.PW, self.PH, self.PAD
        per = cols * rows
        pages = []
        fb = font_manager.findfont(font_manager.FontProperties(family="DejaVu Sans", weight="bold"))
        for s in range(0, len(panels), per):
            chunk = panels[s:s + per]
            nrows = math.ceil(len(chunk) / cols)
            page = Image.new("RGB", (cols * PW + (cols + 1) * PAD, nrows * PH + (nrows + 1) * PAD + 70), (250, 246, 235))
            d = ImageDraw.Draw(page)
            d.text((PAD, 18), f"{title}  ·  page {s // per + 1}", font=ImageFont.truetype(fb, 28), fill=(20, 20, 20))
            for k, p in enumerate(chunk):
                x = PAD + (k % cols) * (PW + PAD)
                y = 70 + PAD + (k // cols) * (PH + PAD)
                page.paste(self.draw_panel(p, (arts or {}).get(p["panel_id"])), (x, y))
            pages.append(page)
        return pages

    # ---- retrieval (RAG) -------------------------------------------------------------------------------------------
    def _build_retriever(self):
        # unigram TF-IDF (5,022 terms): the best representation in the Deliverable-4 embedding-size study
        self.vec = TfidfVectorizer(stop_words="english", token_pattern=r"(?u)\b[A-Za-z]{3,}\b", min_df=2, max_df=0.5, sublinear_tf=True, ngram_range=(1, 1))
        self.R = self.vec.fit_transform(self.scenes["text"])

    def retrieve(self, query, k=3, franchise=None):
        sims = cosine_similarity(self.vec.transform([query]), self.R).ravel()
        if franchise:
            sims = np.where(self.scenes["franchise"].values == franchise, sims, -1)
        top = np.argsort(-sims)[:k]
        return self.scenes.iloc[top].assign(similarity=sims[top])

    def build_messages(self, question, franchise=None, k=3, use_retrieval=True):
        if not use_retrieval:
            return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": f"WHAT IF: {question}"}], self.scenes.iloc[0:0]
        rows = self.retrieve(question, k=k, franchise=franchise)
        blocks = [f"[{i + 1}] {r.movie} - {r.heading}\n{fix_text(clip(r.text, 70))}" for i, r in enumerate(rows.itertuples())]
        return [{"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": "CONTEXT SCENES:\n" + "\n\n".join(blocks) + f"\n\nWHAT IF: {question}"}], rows

    def check_answer(self, ans, question, ctx_rows):
        """does the LLM obey our rules?  length, exactly 3 panels, no characters from outside the retrieved context"""
        words = len(re.findall(r"\w+", ans))
        panels = len(set(re.findall(r"panel\s*([123])", ans, re.I)))
        allowed = question + " " + " ".join(ctx_rows["text"]) + " " + " ".join(ctx_rows["label"])
        mentioned = {c for c in self.chars["character"] if len(c) >= 3 and re.search(r"\b%s\b" % re.escape(c.title()), ans)}
        outside = sorted(c.title() for c in mentioned if not re.search(r"\b%s\b" % re.escape(c), allowed, re.I))
        problems = []
        if words > 120:
            problems.append(f"{words} words (limit 120)")
        if panels != 3:
            problems.append(f"{panels} panels (need exactly 3)")
        if outside and len(ctx_rows):
            problems.append("characters not in the retrieved scenes: " + ", ".join(outside))
        return problems

    def what_if(self, question, franchise=None, k=3, use_retrieval=True, api_key="", max_tries=2, llm=None):
        """retrieve -> prompt -> LLM -> rule check (+ one rewrite if a rule is broken). `llm` can be replaced for tests."""
        llm = llm or (lambda m: llm_chat(m, api_key))
        msgs, rows = self.build_messages(question, franchise, k, use_retrieval)
        res = dict(question=question, context=rows, messages=msgs, answer=None, attempts=[], problems=None)
        for attempt in range(max_tries):
            ans = llm(msgs)
            if ans is None:
                break
            problems = self.check_answer(ans, question, rows)
            res["attempts"].append(dict(answer=ans, problems=problems))
            res["answer"], res["problems"] = ans, problems
            if not problems:
                break
            msgs = msgs + [{"role": "assistant", "content": ans},
                           {"role": "user", "content": "Your answer broke these rules: " + "; ".join(problems) +
                            ". Rewrite it: exactly 3 panels, at most 120 words, only characters and events from the CONTEXT."}]
        return res

    # ---- character explorer ----------------------------------------------------------------------------------------
    def top_characters(self, franchise, n=40):
        return list(self.graph_tables[franchise].head(n).index)

    def character_card(self, franchise, name):
        t = self.graph_tables[franchise]
        row = t.loc[name]
        G = self.graphs[franchise]
        nbrs = sorted(((o, G[name][o]["weight"]) for o in G[name]), key=lambda x: -x[1])[:10] if name in G else []
        per_film = (self.lines[(self.lines.franchise == franchise) & (self.lines.character == name)].groupby("movie").size()
                    .reindex(self.films(franchise)).fillna(0).astype(int))
        return dict(rank=int(list(t.index).index(name)) + 1, of=len(t), importance=float(row["importance"]), pagerank=float(row["pagerank"]),
                    betweenness=float(row["betweenness"]), lines=int(row["dialogue_lines"]), films=int(row["films"]), community=int(row["community"]),
                    neighbours=pd.DataFrame(nbrs, columns=["co-star", "shared scenes"]), per_film=per_film)

    def network_figure(self, franchise, focus=None, n=14):
        """plotly network: the top-n characters, or the n closest co-stars of `focus`"""
        import plotly.graph_objects as go
        G = self.graphs[franchise]
        if focus and focus in G:
            keep = [focus] + [o for o, _ in sorted(((o, G[focus][o]["weight"]) for o in G[focus]), key=lambda x: -x[1])[:n]]
        else:
            keep = list(self.graph_tables[franchise].head(n).index)
        H = G.subgraph([k for k in keep if k in G])
        pos = nx.spring_layout(H, seed=SEED, weight="weight", k=0.9)
        pal = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2", "#7f7f7f"]
        ex, ey = [], []
        for u, v in H.edges():
            ex += [pos[u][0], pos[v][0], None]
            ey += [pos[u][1], pos[v][1], None]
        fig = go.Figure(go.Scatter(x=ex, y=ey, mode="lines", line=dict(width=0.8, color="rgba(120,120,120,0.45)"), hoverinfo="none"))
        xs, ys = [p[0] for p in pos.values()], [p[1] for p in pos.values()]
        names = list(pos.keys())
        fig.add_trace(go.Scatter(
            x=xs, y=ys, mode="markers+text", text=[nm.title() for nm in names], textposition="top center", textfont=dict(size=10),
            marker=dict(size=[16 + 38 * self.importance[franchise].get(nm, 0) for nm in names],
                        color=[pal[self.comm_of[franchise].get(nm, 0) % len(pal)] for nm in names], line=dict(width=1.5 if focus else 0.5, color="white")),
            hovertext=[f"{nm.title()}<br>importance {self.importance[franchise].get(nm, 0):.2f}<br>{int(self.graph_tables[franchise].loc[nm, 'dialogue_lines'])} lines"
                       for nm in names], hoverinfo="text"))
        fig.update_layout(showlegend=False, height=470, margin=dict(l=5, r=5, t=5, b=5), xaxis=dict(visible=False), yaxis=dict(visible=False),
                          plot_bgcolor="rgba(0,0,0,0)")
        return fig

    def timeline_figure(self, franchise, name):
        """where in each film does the character appear? (scene position 0-100%)"""
        import plotly.graph_objects as go
        fig = go.Figure()
        for m in self.films(franchise):
            g = self.ctx[m]["df"]
            pos = [p * 100 for p, ps in zip(g["pos"], g["present"]) if name in ps]
            fig.add_trace(go.Scatter(x=pos, y=[m] * len(pos), mode="markers", marker=dict(size=9, opacity=0.6), name=m, showlegend=False,
                                     hovertemplate="%{x:.0f}% into the film<extra></extra>"))
        fig.update_layout(height=60 + 55 * len(self.films(franchise)), margin=dict(l=5, r=5, t=5, b=5), xaxis_title="position in the film (%)",
                          xaxis=dict(range=[0, 100]))
        return fig

    def whos_who(self, films, n=6):
        """most talkative characters of the films you are catching up on"""
        sub = self.lines[self.lines["movie"].isin(films) & (~self.lines["low_confidence"])]
        top = sub["character"].value_counts().head(n)
        fr = self.scenes.loc[self.scenes.movie == films[0], "franchise"].iloc[0]
        rows = []
        for c, n_lines in top.items():
            G = self.graphs[fr]
            co = sorted(((o, G[c][o]["weight"]) for o in G[c]), key=lambda x: -x[1])[:3] if c in G else []
            rows.append({"character": c.title(), "lines in these films": int(n_lines), "most often with": ", ".join(o.title() for o, _ in co)})
        return pd.DataFrame(rows)

    def stats(self):
        s = self.scenes
        return dict(films=int(s["movie"].nunique()), scenes=len(s), eligible=int(s["eligible"].sum()), dialogue_lines=len(self.lines),
                    characters=int(self.chars["character"].nunique()), edges=len(self.edges), franchises=self.franchises)


# ------------------------------------------------------------------------------------------------ optional external APIs
def llm_chat(messages, api_key="", timeout=90):
    """free Pollinations LLM endpoint (key-less works; an optional key uses the keyed gateway). Falls back to a faster model once."""
    for model in ("openai", "openai-fast"):
        try:
            if api_key:
                r = requests.post("https://gen.pollinations.ai/v1/chat/completions", json={"model": model, "messages": messages},
                                  headers={"Authorization": f"Bearer {api_key}"}, timeout=timeout)
            else:
                r = requests.post("https://text.pollinations.ai/openai", json={"model": model, "messages": messages, "private": True}, timeout=timeout)
            r.raise_for_status()
            return r.json()["choices"][0]["message"]["content"]
        except Exception:
            continue
    return None


ART_DIR = Path(__file__).parent / "data" / "art_cache"


def art_key(prompt):
    return hashlib.sha1(prompt.encode("utf-8")).hexdigest()[:16]


def cached_art(prompt, art_dir=None):
    """pre-made artwork shipped with the app (instant, no internet). Returns a PIL image or None."""
    f = Path(art_dir or ART_DIR) / f"{art_key(prompt)}.jpg"
    try:
        return Image.open(f).convert("RGB") if f.exists() else None
    except Exception:
        return None


def save_art(prompt, img, art_dir=None):
    d = Path(art_dir or ART_DIR)
    d.mkdir(parents=True, exist_ok=True)
    img.convert("RGB").save(d / f"{art_key(prompt)}.jpg", quality=85)


def fetch_art(prompt, api_key="", seed=SEED, size=(760, 560), timeout=90, use_cache=True):
    """artwork for one panel: the shipped cache first, then the optional free image API (None if neither works)"""
    if use_cache:
        hit = cached_art(prompt)
        if hit is not None:
            return hit
    q = urllib.parse.quote(prompt[:400])
    if api_key:
        url, headers = f"https://gen.pollinations.ai/image/{q}?width={size[0]}&height={size[1]}&seed={seed}&nologo=true", {"Authorization": f"Bearer {api_key}"}
    else:
        url, headers = f"https://image.pollinations.ai/prompt/{q}?width={size[0]}&height={size[1]}&seed={seed}&nologo=true", {}
    try:
        r = requests.get(url, headers=headers, timeout=timeout)
        r.raise_for_status()
        return Image.open(io.BytesIO(r.content)).convert("RGB")
    except Exception:
        return None


RECAP_SYSTEM = ("You write short, spoiler-light movie recaps. Use ONLY the bullet facts you are given; do not add events, names or places that are not "
                "in them. Write one flowing paragraph of at most 80 words per film, in the order given.")


def polish_recap(recap, api_key=""):
    """optional AI step: turn the algorithm's bullet recap into readable prose (facts stay the algorithm's)"""
    facts = "\n\n".join(f"FILM: {m}\n" + "\n".join("- " + re.sub(r"\*\*", "", b) for b in bullets) for m, bullets in recap.items())
    return llm_chat([{"role": "system", "content": RECAP_SYSTEM}, {"role": "user", "content": facts}], api_key)
