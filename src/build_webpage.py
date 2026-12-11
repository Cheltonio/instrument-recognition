#!/usr/bin/env python
"""Build docs/index.html from results/results.json (+ optional writeup/findings.md).

Every number in the generated sentences and table comes from results.json. The commentary
(what the numbers mean) lives in writeup/findings.md, written after the real run, in sections
that each start with a line like `## results`:
    ## results     -> under the results table
    ## failures    -> in "Where it still gets things wrong"
    ## data        -> in "Does more data help?"
    ## limits      -> extra paragraph at the end of "Limitations"
    ## conclusion  -> in "What I take from this"
Text with no `## key` line at all is treated as the `results` section.
"""
from __future__ import annotations

import argparse
import html
import json
import re
from pathlib import Path

KEYS = ("results", "rules", "failures", "data", "limits", "conclusion")

PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="color-scheme" content="dark">
<meta name="theme-color" content="#0f1216">
<title>Recognizing Instruments in Music with Machine Learning</title>
<style>
:root{--bg:#0f1216;--card:#161a20;--ink:#d3d8df;--head:#eef0f4;--mute:#8d96a3;--line:#262b33;--accent:#6cb2ff}
*{box-sizing:border-box}
html{-webkit-text-size-adjust:100%}
body{margin:0;background:var(--bg);color:var(--ink);font:18px/1.78 Georgia,'Iowan Old Style','Times New Roman',serif}
main{max-width:680px;margin:0 auto;padding:64px 22px 110px}
h1{font:700 2.05rem/1.22 system-ui,-apple-system,'Segoe UI',sans-serif;color:var(--head);margin:0 0 .35em;letter-spacing:-.01em}
h2{font:650 1.25rem/1.3 system-ui,-apple-system,'Segoe UI',sans-serif;color:var(--head);margin:2.5em 0 .2em}
.by{font:.95rem system-ui,-apple-system,'Segoe UI',sans-serif;color:var(--mute);margin:0 0 2.4em}
p{margin:1em 0}
.lead{font-size:1.08em;color:var(--head)}
a{color:var(--accent);text-decoration:none;border-bottom:1px solid #6cb2ff55}
a:hover{border-bottom-color:var(--accent)}
figure{margin:1.8em 0}
figure img{display:block;width:100%;height:auto;border-radius:8px;border:1px solid var(--line)}
figcaption{font:.84rem/1.5 system-ui,-apple-system,'Segoe UI',sans-serif;color:var(--mute);margin-top:.6em}
table{width:100%;border-collapse:collapse;margin:1.6em 0 .4em;font:.9rem system-ui,-apple-system,'Segoe UI',sans-serif}
th,td{padding:10px 8px;border-bottom:1px solid var(--line);text-align:right;font-variant-numeric:tabular-nums}
th:first-child,td:first-child{text-align:left}
th{color:var(--mute);font-weight:600;font-size:.8rem}
tr.best td{color:var(--head);font-weight:650}
.note{font:.82rem/1.5 system-ui,-apple-system,'Segoe UI',sans-serif;color:var(--mute)}
code{font:.84em ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;background:var(--card);padding:1px 6px;border-radius:4px;color:#c6d4e6}
pre{background:var(--card);border:1px solid var(--line);padding:14px 16px;border-radius:8px;overflow-x:auto;font:.82rem/1.6 ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;color:#c6d4e6;margin:1.4em 0}
.smoke{font:600 .85rem system-ui,sans-serif;color:#f0b27a;background:#2a1d12;border:1px solid #5a3a1a;padding:8px 12px;border-radius:6px;margin-bottom:2em}
@media (max-width:520px){body{font-size:17px}h1{font-size:1.65rem}th,td{padding:8px 4px}}
</style></head><body><main>
{{SMOKE}}
<h1>Recognizing Instruments in Music with Machine Learning</h1>
<p class="by">Chelton Forbes &middot; Digital Revolution: From Foundations to Future Trends &middot; HW 4</p>

<p class="lead">{{LEAD}}</p>

<h2>The problem</h2>
<p>Every music app, sample library and production tool eventually wonders the same thing about a recording: what&rsquo;s actually in it? Is that a clarinet or a saxophone? Is the solo a violin? Right now a lot of that gets tagged by hand or guessed from metadata, which is slow and not very consistent. I wanted to see if a model could listen to a short clip of real music and name the instrument that stands out most.</p>
<p>In the language of lecture, this is an umbrella problem: the prediction doesn&rsquo;t change the music, it just helps someone decide what to do with it, like how to file a track or what to recommend. If it&rsquo;s wrong, you get a mis-filed song, not a denied loan, which made it a pretty comfortable place to practice testing a model honestly.</p>

<h2>Why machine learning?</h2>
<p>You can try this without machine learning, and I did. I wrote a short list of rules by hand (a dark, steady sound is probably an organ; a bright, wide one is probably a trumpet) to use as a baseline. The catch is that what makes a clarinet sound like a clarinet is a subtle pattern, and real recordings pile a band, reverb and production on top of it. I couldn&rsquo;t write down all the right rules if I tried. So instead of telling the computer the rules, you show it thousands of labeled clips and let it work out the pattern on its own. Then you find out whether it really learned anything by testing it on music it has never heard.</p>

<h2>The data</h2>
<p>I used <b>IRMAS</b>, a dataset of labeled music clips from the Music Technology Group at Universitat Pompeu Fabra (<a href="https://doi.org/10.5281/zenodo.1290750">doi.org/10.5281/zenodo.1290750</a>; <a href="https://www.upf.edu/web/mtg/irmas">project page</a>). It is free for non-commercial use, so I downloaded it for this class. The audio isn&rsquo;t in my public repository; the code downloads it directly. What <i>is</i> in the repository is a manifest listing every training and test file I used, so anyone can check exactly what the results are based on.</p>
<p>The training set has {{N_TRAIN}} three-second clips cut from about {{N_REC}} recordings (my estimate, based on the filenames), each labeled with its main instrument out of 11: cello, clarinet, flute, acoustic guitar, electric guitar, organ, piano, saxophone, trumpet, violin and voice. The dataset authors also provide a separate test set of {{N_TEST}} clips from different music. {{N_TEST_SINGLE}} of those have exactly one labeled instrument, and {{N_TEST_MULTI}} have several. I score the model mainly on the single-instrument clips, where there is one clear right answer.</p>

<h2>How the model works</h2>
<p>The input is a short audio clip, and the output is a guess among the 11 instruments. Models work from numbers, not raw sound, so I first turn each clip into {{N_FEATURES}} numbers that describe how it sounds, such as how bright, noisy or bass-heavy it is. For longer test clips, the model guesses on each three-second piece and the guesses are averaged.</p>
<p>I tried three standard models. <b>Logistic regression</b> is the simplest: quick and easy to explain, but it can only separate instruments with straight lines. A <b>random forest</b> is a few hundred small decision trees (basically flowcharts of yes/no questions about the sound) that each make a guess and then vote. <b>Gradient boosting</b> also uses lots of small trees, but it builds them one at a time, and each new tree is trained to fix the mistakes the earlier ones made. That often makes it the most accurate of the three, though it has more settings to tune and it&rsquo;s easier to overfit. I skipped deep neural networks on purpose. These models train in minutes on a laptop and I can look inside them, and I wanted to test the lecture point that complex models don&rsquo;t always beat simple ones. The tradeoff is that I gave up whatever a model that learns straight from the raw audio might pick up.</p>

<h2>How I tested it</h2>
<p>The most important rule was to never grade a model on music it had already heard. The official test music stayed completely separate: the models never saw it while learning, and I only looked at the results after I&rsquo;d settled on which model to use. To choose between models, I set aside some of the training songs and compared them there, keeping clips from the same song together so a model never got quizzed on a song it had partly seen.</p>
<p>I use two scores. <b>Accuracy</b> is the simple one: the share of clips where the model named the right instrument. <b>Average score per instrument</b> (the technical name is macro-F1) takes a little more explaining. It scores the model on each instrument separately, blending how often its guesses for that instrument are right with how many of the real ones it caught, and then averages those 11 scores so every instrument counts equally. That matters because a model could nail piano and voice, never get a saxophone right, and still look great on accuracy, since pianos and voices are everywhere. This score doesn&rsquo;t let it get away with that. Since any test set is finite, I also checked how much each score could move by chance (the short lines on the chart). For comparison, I included always guessing the most common instrument (voice) and my hand-written rules.</p>

<h2>What happened</h2>
{{TABLE}}
<figure><img src="figures/model_comparison.png" alt="Bar chart comparing the models and the two baselines"><figcaption>Average score per instrument (macro-F1) on single-instrument test clips. The short lines show how much a score could plausibly move by chance.</figcaption></figure>
{{FIND_results}}

<h2>Where it still gets things wrong</h2>
<figure><img src="figures/confusion_matrix.png" alt="Confusion matrix"><figcaption>Each row is the true instrument; each cell shows how often the model guessed each instrument for it. A bright diagonal means correct guesses.</figcaption></figure>
{{CONFUSIONS}}
{{FIND_failures}}

<h2>Does more data help?</h2>
<p>Lecture made the point that more data isn&rsquo;t always the answer, so I trained the random forest on 10%, 25%, 50% and 100% of the training songs and checked each version on songs held out from training and on the official test music.</p>
<figure><img src="figures/learning_curve.png" alt="Learning curve"><figcaption>Average score per instrument (macro-F1) as the amount of training data grows.</figcaption></figure>
{{FIND_data}}

<h2>Limitations</h2>
<p>The model only knows 11 instruments and only guesses the most prominent one, while real songs have lots going on at once, and drums and synthesizers aren&rsquo;t labeled. The clips are three seconds long and from Western music, so I can&rsquo;t say how it would do on other styles or on whole songs. &ldquo;Most prominent&rdquo; is also a judgment call by the people who labeled the data, so some of the model&rsquo;s mistakes might just be reasonable disagreements. And the model only tells us what a clip sounds like, not why, so before using it on a different music library I&rsquo;d want to test it there first.</p>
{{FIND_limits}}

<h2>What I take from this</h2>
{{FIND_conclusion}}

<h2>The code</h2>
<!--REPO-->
<p>The code is built so a bad file doesn&rsquo;t ruin a run. A corrupt or unreadable file is skipped and reported instead of crashing everything, stray system files are ignored, stereo audio is converted to mono, different sample rates are resampled, clips shorter than three seconds are padded with silence, and any file containing invalid numbers is rejected. The only thing it can&rsquo;t fix is a bad guess, which is why the page above shows where those happen. Everything on this page can be reproduced from the project&rsquo;s README (download the data, one command to train and test, one to rebuild this page).</p>
<pre>python src/download_data.py --out data
python src/train_eval.py \\
    --train-dir data/IRMAS-TrainingData \\
    --test-dirs data/IRMAS-TestingData-Part1 \\
                data/IRMAS-TestingData-Part2 \\
                data/IRMAS-TestingData-Part3
python src/build_webpage.py</pre>

</main></body></html>
"""


def pct(x):
    return f"{100 * x:.1f}%"


def parse_findings(text: str) -> dict:
    """Split findings.md into {key: [paragraphs]} using `## key` marker lines."""
    if not re.search(r"^##\s*(%s)\s*$" % "|".join(KEYS), text, re.M | re.I):
        return {"results": [p.strip() for p in text.split("\n\n") if p.strip()]}
    out, cur = {}, None
    for line in text.splitlines():
        m = re.match(r"^##\s*(\w+)\s*$", line.strip(), re.I)
        if m and m.group(1).lower() in KEYS:
            cur = m.group(1).lower()
            out.setdefault(cur, [])
            out[cur].append("")
        elif cur is not None:
            if line.strip() == "":
                out[cur].append("")
            else:
                out[cur][-1] = (out[cur][-1] + " " + line.strip()).strip()
    return {k: [p for p in v if p] for k, v in out.items()}


def paras(items) -> str:
    return "".join(f"<p>{html.escape(p)}</p>" for p in items)


def build(results_path: Path, findings_path: Path, out_path: Path, repo_url: str = ""):
    r = json.loads(results_path.read_text())
    d = r["data"]
    best = r["best_model"]
    test = r["test"]
    ci = r["bootstrap_ci_95"]

    order = ["Majority class", "Hand-written rules", "Logistic regression", "Random forest", "Gradient boosting"]
    labels = {
        "Majority class": "Always guess the most common instrument",
        "Hand-written rules": "My hand-written rules",
    }
    rows = []
    for name in order:
        t = test[name]
        lo, hi = ci[name]["macro_f1"]
        cls = ' class="best"' if name == best else ""
        shown = labels.get(name, name) + (" *" if name == best else "")
        rows.append(
            f"<tr{cls}><td>{html.escape(shown)}</td><td>{pct(t['accuracy'])}</td>"
            f"<td>{t['macro_f1']:.2f} <span class='note'>({lo:.2f}&ndash;{hi:.2f})</span></td></tr>"
        )
    table = (
        "<table><tr><th>Method</th><th>Accuracy</th><th>Avg. score per instrument <span class='note'>(macro-F1)</span></th></tr>"
        + "".join(rows)
        + "</table>"
        f"<p class='note'>Scores on the {d['n_test_single']:,} test clips with exactly one labeled instrument. "
        "* The model I chose, because it scored best when I compared models before looking at the test music.</p>"
    )

    words = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"]
    out_of_ten = words[round(test[best]["accuracy"] * 10)]
    lead = (
        "For this project I built a model that listens to a short clip of music and guesses which instrument "
        "is most prominent. I trained it on labeled clips from the IRMAS dataset and tested it on separate music "
        f"it had never heard. The best model was right about {out_of_ten} times out of ten, which is much better "
        "than guessing, but not for every instrument. This page covers why I "
        "chose the problem, how I tested the model, and where it still falls short."
    )

    find = {}
    if findings_path.exists():
        find = parse_findings(findings_path.read_text())
    else:
        print("NOTE: writeup/findings.md not found; pages will have no commentary yet.")
    for k, v in list(find.items()):  # don't publish the placeholder text by accident
        if any(p.startswith("(Write") for p in v):
            find[k] = []
            print("NOTE: findings.md still has its placeholder text; commentary left out.")

    conf = ""
    tc = r.get("top_confusions") or []
    if tc:
        bits = [f"{c['actual']} heard as {c['predicted']} ({c['count']} clips)" for c in tc[:3]]
        conf = "<p>The most common mix-ups on single-instrument test clips were " + "; ".join(bits) + ".</p>"

    smoke = ""
    if r["settings"].get("fast_mode"):
        smoke = '<div class="smoke">SMOKE-TEST BUILD: these numbers come from fake synthetic audio, not IRMAS.</div>'

    page = PAGE
    subs = {
        "SMOKE": smoke,
        "LEAD": lead,
        "N_TRAIN": f"{d['n_train_excerpts']:,}",
        "N_REC": f"{d['n_train_recordings_est']:,}",
        "N_TEST": f"{d['n_test_excerpts']:,}",
        "N_TEST_SINGLE": f"{d['n_test_single']:,}",
        "N_TEST_MULTI": f"{d['n_test_multi']:,}",
        "N_FEATURES": str(d["n_features"]),
        "TABLE": table,
        "CONFUSIONS": conf,
    }
    for k in KEYS:
        subs[f"FIND_{k}"] = paras(find.get(k, []))
    for key, val in subs.items():
        page = page.replace("{{" + key + "}}", val)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    link = (f'<p>All the code, the file manifests and the README are in the <a href="{html.escape(repo_url)}">public GitHub repository</a>.</p>'
            if repo_url else "")
    page = page.replace("<!--REPO-->", link)
    out_path.write_text(page, encoding="utf-8")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results/results.json")
    ap.add_argument("--findings", default="writeup/findings.md")
    ap.add_argument("--out", default="docs/index.html")
    ap.add_argument("--repo-url", default="", help="public GitHub repo URL, shown in The code section")
    a = ap.parse_args()
    build(Path(a.results), Path(a.findings), Path(a.out), a.repo_url)
