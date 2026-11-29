🎬 PlotTwist

Skipped the earlier films? Catch up in under a minute. PlotTwist turns a film saga into a comic-style recap, a character map and a “what if?” story machine, all grounded in the real scripts.

👉 Live app: https://plottwist-f26-2.streamlit.app/

What you can do
📖 Catch me up — choose the film you're about to watch and get a comic recap of the earlier films, a “who's who”, and an explanation of why each scene was picked. Download the comic as PNG.
👥 Characters — see how important a character is, who they share scenes with, where they appear in each film, and an interactive map of their circle.
🔮 What if? — ask “What if Gandalf had not fallen in Moria?” PlotTwist finds the closest real scenes and (optionally) an AI writes three comic beats based only on them.

Sagas included: The Lord of the Rings (3 films) and the Star Wars original trilogy (3 films).

How it works

Scripts → scenes, speakers and dialogue → a character graph (PageRank, communities) → scene scoring with TextRank and other signals → key-scene selection spread across the film → rule-based comic panels → a comic page layout engine. “What if?” uses TF-IDF search over all scenes plus a strict prompt. The AI services (artwork, storytelling) are optional extras: everything else runs on our own code and works offline.

Run it on your computer
bash
git clone https://github.com/Maryamkiani09/PlotTwist.git && cd PlotTwist
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py                                    # opens http://localhost:8501
Deploy your own copy (free)
Fork or push this repo to GitHub (keep data/processed/ and data/art_cache/).
On https://share.streamlit.io choose New app, pick the repo, main file app.py, then Deploy.
(Optional) Settings → Secrets: POLLINATIONS_API_KEY = "..." raises the free AI services' limits. The app works without it.
Project layout
app.py              the web app
plottwist_core.py   all algorithms (graph, scoring, selection, panels, comic layout, search, AI helpers)
make_art_cache.py   pre-paints comic panels into data/art_cache/ so they appear instantly
data/processed/     scenes, dialogue and character data
data/art_cache/     pre-made artwork
tests/              automated tests  (pip install pytest && pytest -q)
Credits & notice

Built with Streamlit, NetworkX, scikit-learn, Plotly and Pillow. Optional free AI services by Pollinations. PlotTwist is a fan-made, non-commercial project and is not affiliated with the studios or rights holders of these films. Film titles, characters and scripts belong to their respective owners.