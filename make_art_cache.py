"""Pre-generate AI artwork for every panel of the default catch-ups and save it in data/art_cache/.
Run ONCE on a computer with internet:   python make_art_cache.py            (about 40 minutes without an API key, a few minutes with one)
Optional key for faster runs:           set POLLINATIONS_API_KEY=sk_...   (Windows)   /   export POLLINATIONS_API_KEY=sk_...   (Mac/Linux)
Safe to stop and re-run: panels that already have an image are skipped.  Then commit the data/art_cache folder to GitHub.
"""
import os
import time

import plottwist_core as pc

KEY = os.environ.get("POLLINATIONS_API_KEY", "")
WAIT = 2 if KEY else 45                      # key-less free tier needs ~45 s between images (the value that worked in the Deliverable 3 notebook)
eng = pc.Engine("data/processed")
w, lam = pc.PRESETS["Recommended (tuned on story events)"]

todo = {}
for fr in eng.franchises:
    films = eng.films(fr)
    for target in films[1:]:                 # same defaults as the app: 12 key scenes, 4 scenes per film
        panels, _, _ = eng.catchup(films[:films.index(target)], w, lam, 12, 4)
        for p in panels:
            todo.setdefault(pc.art_key(p["image_prompt"]), p["image_prompt"])
print(f"{len(todo)} unique panels to cover")

done = failed = 0
for n, prompt in enumerate(todo.values(), 1):
    if pc.cached_art(prompt) is not None:
        continue
    img = None
    for attempt in range(3):
        img = pc.fetch_art(prompt, KEY, use_cache=False)
        if img is not None:
            break
        time.sleep(30)
    if img is None:
        failed += 1
        print(f"[{n}/{len(todo)}] FAILED  {prompt[:60]}")
    else:
        pc.save_art(prompt, img)
        done += 1
        print(f"[{n}/{len(todo)}] saved   {prompt[:60]}")
    time.sleep(WAIT)
print(f"finished: {done} new, {failed} failed. Re-run if anything failed, then upload data/art_cache/ to GitHub.")
