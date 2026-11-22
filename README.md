# 🎬 PlotTwist — AI-powered movie catch-up with comic-style visual summaries

Group **F26-2** · AI2002 Artificial Intelligence (BS-SE-5A) · Track A (Application Development)

Pick the film you are about to watch, and PlotTwist gives you a **comic-style recap of the earlier films**, a **character map**, and a **“What if?” simulator** grounded in the real scripts.
Franchises: *Lord of the Rings* (3 films) and the *Star Wars* original trilogy (3 films).

> **Our algorithms do the heavy lifting; AI only supports them.** Scene picking, comic layout, character graph and retrieval are our own code.
> The free LLM / image services are optional extras (the app works without them).

## Features
| Tab | What it does |
|---|---|
| 🎬 Catch me up | Scores every scene (6 features incl. TextRank), picks key scenes with MMR + a timeline quota, turns them into comic panels, draws comic pages (PNG zip / JSON download), shows *why* each scene was chosen and a “who's who”. Optional AI artwork + AI-polished recap. |
| 👥 Characters | Importance rank, dialogue per film, closest co-stars, where the character appears in each film, interactive network (hover). |
| 🔮 What if? | TF-IDF retrieval of the 3 most relevant real scenes → strict system prompt → optional LLM answer in 3 comic beats → automatic rule check (3 panels, ≤120 words, only characters from the scenes) with one rewrite. Optional no-retrieval baseline. |
| ℹ️ About & evaluation | Dataset size, measured quality (49 gold story events), fairness check, limitations. |

## Run it locally
```bash
git clone <your-repo-url> && cd <repo>
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py                                    # opens http://localhost:8501
```
The first start takes a few seconds (it builds the models); after that every click answers in well under a second.

## Deploy (free) on Streamlit Community Cloud
1. Push this folder to a GitHub repository (the `data/processed/` CSVs must be included; raw scripts are not needed and are git-ignored).
2. Go to <https://share.streamlit.io>, sign in with GitHub and press **New app**.
3. Choose the repo, branch `main`, **Main file path: `app.py`**, press **Deploy**.
4. Copy the public `https://<name>.streamlit.app` link into the report.
5. *(Optional)* **Settings → Secrets**: `POLLINATIONS_API_KEY = "sk_..."` for higher AI rate limits. No key is required.

> The processed CSVs contain script text. Keep the repository **private** (Streamlit Community Cloud supports private repos) or share it only with your instructor.

## Run the tests
```bash
pip install pytest
pytest -q          # 19 tests: algorithms, rule checker, retrieval, and the whole web app (all tabs)
```

## Project structure
```
app.py                 Streamlit user interface (4 tabs)
make_art_cache.py      one-off script: pre-generates AI artwork into data/art_cache/ (shipped with the app)
plottwist_core.py      all algorithms (graph, scoring, selection, panels, comic composer, retrieval, LLM/image helpers)
data/art_cache/        pre-made comic artwork (optional; panels without it use the built-in art)
data/processed/        Phase-2 dataset: scenes.csv, dialogue_lines.csv, characters.csv, character_edges.csv
tests/                 automated tests
F26-2.ipynb            reproducibility notebook (runs every feature headless + the evaluation)
requirements.txt       dependencies
```

## Results (49 gold story events, 12 scenes per film)
| Method | Event recall |
|---|---|
| PlotTwist recommended model (in-sample) | 0.694 |
| Longest scenes (baseline) | 0.633 |
| PlotTwist recommended model (leave-one-film-out estimate) | 0.612 |
| PlotTwist Phase-3 model | 0.449 |
| Evenly spaced / random | 0.265 / 0.254 |

Honest reading: the leave-one-film-out estimate is about level with simply picking the longest scenes. Details, error analysis and the fairness check are in Deliverable 4.

## Credits
Scripts: Script Slug, DocumentCloud and IMSDb copies, used for a non-commercial university project; film names and characters belong to their owners.
Optional free services: [Pollinations](https://pollinations.ai) (image + text).
