#!/usr/bin/env python
"""Build docs/index.html from results/results.json (+ optional writeup/findings.md).

Every number on the page comes from results.json, so the webpage can't drift away from the code.
The free-text findings (what the numbers mean) live in writeup/findings.md, written after the real run.
findings.md can hold up to four sections, each starting with a line like `## results`:
    ## results   -> under the results table
    ## rules     -> in "Against the rules"
    ## failures  -> in "Where it still gets things wrong"
    ## data      -> in "Does more data help?"
Text with no `## key` line at all is treated as the `results` section.
"""
from __future__ import annotations

import argparse
import html
import json
import re
from pathlib import Path

PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="color-scheme" content="dark">
<meta name="theme-color" content="#0f1216">
<title>Can a computer hear which instrument is playing?</title>
<style>
:root{--bg:#0f1216;--card:#161a20;--ink:#d3d8df;--head:#eef0f4;--mute:#8d96a3;--line:#262b33;--accent:#6cb2ff}
*{box-sizing:border-box}
html{-webkit-text-size-adjust:100%}
body{margin:0;background:var(--bg);color:var(--ink);font:18px/1.78 Georgia,'Iowan Old Style','Times New Roman',serif}
main{max-width:680px;margin:0 auto;padding:64px 22px 110px}
h1{font:700 2.15rem/1.2 system-ui,-apple-system,'Segoe UI',sans-serif;color:var(--head);margin:0 0 .35em;letter-spacing:-.01em}
h2{font:650 1.28rem/1.3 system-ui,-apple-system,'Segoe UI',sans-serif;color:var(--head);margin:2.6em 0 .2em}
.by{font:.95rem system-ui,-apple-system,'Segoe UI',sans-serif;color:var(--mute);margin:0 0 2.4em}
p{margin:1em 0}
.lead{font-size:1.08em;color:var(--head)}
a{color:var(--accent);text-decoration:none;border-bottom:1px solid #6cb2ff55}
a:hover{border-bottom-color:var(--accent)}
figure{margin:1.8em 0}
figure img{display:block;width:100%;height:auto;border-radius:8px;border:1px solid var(--line)}
figcaption{font:.84rem/1.5 system-ui,-apple-system,'Segoe UI',sans-serif;color:var(--mute);margin-top:.6em}
table{width:100%;border-collapse:collapse;margin:1.6em 0 .4em;font:.86rem system-ui,-apple-system,'Segoe UI',sans-serif}
th,td{padding:9px 8px;border-bottom:1px solid var(--line);text-align:right;font-variant-numeric:tabular-nums}
th:first-child,td:first-child{text-align:left}
th{color:var(--mute);font-weight:600;font-size:.78rem}
tr.best td{color:var(--head);font-weight:650}
.note{font:.82rem/1.5 system-ui,-apple-system,'Segoe UI',sans-serif;color:var(--mute)}
code{font:.84em ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;background:var(--card);padding:1px 6px;border-radius:4px;color:#c6d4e6}
pre{background:var(--card);border:1px solid var(--line);padding:14px 16px;border-radius:8px;overflow-x:auto;font:.82rem/1.6 ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;color:#c6d4e6;margin:1.4em 0}
.smoke{font:600 .85rem system-ui,sans-serif;color:#f0b27a;background:#2a1d12;border:1px solid #5a3a1a;padding:8px 12px;border-radius:6px;margin-bottom:2em}
footer{margin-top:4em;padding-top:1.2em;border-top:1px solid var(--line)}
@media (max-width:520px){body{font-size:17px}h1{font-size:1.75rem}th,td{padding:8px 4px}}
</style></head><body><main>
{{SMOKE}}
<h1>Can a computer hear which instrument is playing?</h1>
<p class="by">Chelton Forbes &middot; 15.561 Digital Revolution &middot; HW 4</p>

<p class="lead">{{LEAD}}</p>

<h2>Why this problem</h2>
<p>Every music app, sample library and production tool eventually runs into the same quiet question: what is actually in this recording? Is that a clarinet or a saxophone, is that solo a violin, is this track mostly piano? Right now a lot of that gets tagged by hand or guessed from metadata, which is slow and not very consistent. I wanted to see whether a model could listen to a short clip of real music and name the instrument that stands out most.</p>
<p>In the language of lecture, this is an umbrella problem. The prediction doesn&rsquo;t change the music; it only helps someone decide what to do with it, like how to file a track, what to recommend, or what to surface in a search. The stakes are also low, since a wrong label means a mis-filed song and not a denied loan. That made it a comfortable place to practice evaluating a model honestly, without the weight of something like pretrial release.</p>

<h2>Why machine learning, and could we skip it?</h2>
<p>You can try this without ML, and I did. I wrote a short list of rules by hand (a dark, very steady sound is probably an organ; a bright, wide one is probably a trumpet) and I use it throughout as a fair non-AI baseline. The trouble is that timbre, the quality that makes a clarinet sound like a clarinet, is a subtle pattern spread across dozens of measurements, and real recordings pile a band, reverb and production on top. Nobody can write down all the right thresholds by hand.</p>
<p>That is the kind of problem supervised learning is for: show a model thousands of labeled examples and let it find the pattern. But being able to learn a pattern isn&rsquo;t the same as having learned it, which is why the rest of this page is mostly about how I checked.</p>

<h2>The data</h2>
<p>I used <b>IRMAS</b>, a dataset of instrument recordings from the Music Technology Group at Universitat Pompeu Fabra (<a href="https://doi.org/10.5281/zenodo.1290750">doi.org/10.5281/zenodo.1290750</a>; project page at <a href="https://www.upf.edu/web/mtg/irmas">upf.edu/web/mtg/irmas</a>). It is free for non-commercial use, so I downloaded it for coursework and kept the audio out of my public repository. The repo has a download script and checksummed file lists instead.</p>
<p>The training set has {{N_TRAIN}} three-second excerpts of 11 instruments, cut from roughly {{N_REC}} different recordings (I estimate recordings from the filenames). The test set is {{N_TEST}} excerpts from different music, provided by the dataset authors as a separate split; {{N_TEST_SINGLE}} have a single labeled instrument and {{N_TEST_MULTI}} have several.</p>
<figure><img src="figures/class_balance.png" alt="Bar chart of training excerpts per instrument"><figcaption>Training excerpts per instrument. The classes are uneven, so I report macro-averaged scores and not just accuracy.</figcaption></figure>

<h2>What goes in, and what comes out</h2>
<p>The input is a short audio clip and the output is a score for each of the 11 instruments (cello, clarinet, flute, acoustic guitar, electric guitar, organ, piano, saxophone, trumpet, violin and voice); the highest score is the prediction. The labels are IRMAS&rsquo;s human annotations of the predominant instrument.</p>
<p>Models can&rsquo;t read a waveform directly, so each three-second window is first boiled down to {{N_FEATURES}} numbers. These include MFCCs (a compact description of timbre), measures of how bright or wide the sound is, how quickly it changes, how noisy it is, and how much energy sits in the bass. For longer test clips I score every three-second window and average the results.</p>

<h2>Which models, and why</h2>
<p>I compared three standard models. Logistic regression is simple, fast and easy to interpret, but it can only draw straight-line boundaries between instruments. A random forest, which is a few hundred decision trees voting, handles messy interactions between features with little tuning and tells me which features matter, though it is harder to explain. Gradient boosting builds trees one after another to fix earlier mistakes; it is often the most accurate on tables of features, with more knobs to turn and more room to overfit.</p>
<p>I deliberately skipped a deep neural network. These models train in minutes on an ordinary computer and I can look inside them, and I wanted to test the lecture point that complex models don&rsquo;t always beat simple ones instead of assuming it. The cost is that a network learning directly from spectrograms might squeeze out more accuracy, at the price of more compute and less transparency. The two non-AI baselines are always guessing the most common instrument, and my hand-written rules. The rules use cut-offs taken from the feature ranges of the training audio (no labels involved) and were written once, not tuned on results.</p>

<h2>How I tested it</h2>
<p>The most important rule was to never grade a model on music it had already heard. The official IRMAS test split uses different recordings from training, I didn&rsquo;t use it for any decision, and I looked at it once, after choosing a model. To choose between models I set aside part of the training data as a validation set, split by <i>recording</i>, so that two excerpts of the same song never ended up on opposite sides. A random split of clips would leak the song and flatter every model.</p>
<p>For scoring, I use accuracy and macro-F1 on test clips that have exactly one labeled instrument. Macro-F1 averages the F1 score across instruments so that rare ones count as much as common ones. For all test clips, including the multi-instrument ones, I report a top-1 hit rate (is the predicted instrument one of the annotated ones?) and mean average precision, which doesn&rsquo;t depend on picking a threshold. I also put 95% bootstrap intervals on the headline numbers, because a single score from a finite test set can look more certain than it is.</p>

<h2>What happened</h2>
{{TABLE}}
<figure><img src="figures/model_comparison.png" alt="Bar chart comparing models and baselines"><figcaption>Macro-F1 on single-instrument test clips. Lines show 95% bootstrap intervals.</figcaption></figure>
{{FIND_results}}

<h2>Against the rules</h2>
<p>The point of a baseline is to see whether the learning is doing real work, so here is the hand-written rule list next to the best model, instrument by instrument.</p>
<figure><img src="figures/per_class_f1.png" alt="Per-instrument F1 of rules vs best model"><figcaption>F1 for each instrument: hand-written rules vs. the model chosen on validation data.</figcaption></figure>
{{FIND_rules}}

<h2>Where it still gets things wrong</h2>
<figure><img src="figures/confusion_matrix.png" alt="Confusion matrix"><figcaption>Each row is the true instrument; each cell is how often the model predicted each instrument for it.</figcaption></figure>
{{CONFUSIONS}}
{{FIND_failures}}
{{IMPORTANCE}}

<h2>Does more data help?</h2>
<p>Lecture made the point that more data isn&rsquo;t always the right answer to weak predictions, so I trained the random forest on 10%, 25%, 50% and 100% of the training songs and measured each version on held-out training songs and on the official test music.</p>
<figure><img src="figures/learning_curve.png" alt="Learning curve"><figcaption>Shaded bands show variation across random subsets of songs.</figcaption></figure>
{{FIND_data}}

<h2>What this can&rsquo;t tell us</h2>
<p>The labels are narrow: 11 instruments, and only the predominant one. Synthesizers and drums aren&rsquo;t annotated, and real songs have many instruments going at once. The clips are three seconds long and come from Western music, so I can&rsquo;t say anything about, say, gamelan or a full-length track without testing it. &ldquo;Predominant&rdquo; is also a human judgment, and the test set mixes single- and multi-instrument clips, so some of the &ldquo;errors&rdquo; are really disagreements about what counts.</p>
<p>There are a couple of technical caveats too. IRMAS doesn&rsquo;t ship a recording ID, so I infer one from filenames; if that guess is imperfect, my validation scores could be a little optimistic, though the test scores don&rsquo;t depend on it. And I used hand-built features, so a model that learns its own might do better. Most of all, the model says what a clip sounds like and nothing about why. If someone wanted to use it on a new music library, it would need to be checked on that library first, because doing well here doesn&rsquo;t guarantee doing well somewhere else. Saying where the limits are matters as much as reporting the scores.</p>

<h2>When the code meets bad input</h2>
<p>The pipeline is built not to fall over on messy files. Unreadable, empty or non-audio files are skipped and logged, and the run reports how many were skipped. Stereo and other sample rates are converted to mono 22.05 kHz, clips shorter than three seconds are zero-padded, and silent clips still produce valid features. Test annotations with unknown labels are ignored, and a missing data folder produces a clear message that points to the download script.</p>

<h2>Reproducing it</h2>
<pre>pip install -r requirements.txt
python src/download_data.py --out data
python src/train_eval.py --train-dir data/IRMAS-TrainingData \\
    --test-dirs data/IRMAS-TestingData-Part1 data/IRMAS-TestingData-Part2 data/IRMAS-TestingData-Part3
python src/build_webpage.py</pre>
<p>Every number and figure on this page comes from that pipeline (seed {{SEED}}, features at {{SR}} Hz), and the README has the full instructions.</p>

<footer>
<p class="note">I used Claude, an AI coding agent, to help choose the problem, write the pipeline and build this page. I made the calls on the evaluation and checked the results before trusting them; the details are in my separate reflection report.</p>
</footer>

</main></body></html>
"""


def pct(x):
    return f"{100 * x:.1f}%"


def parse_findings(text: str) -> dict:
    """Split findings.md into {key: [paragraphs]} using `## key` marker lines."""
    keys = ("results", "rules", "failures", "data")
    if not re.search(r"^##\s*(%s)\s*$" % "|".join(keys), text, re.M | re.I):
        return {"results": [p.strip() for p in text.split("\n\n") if p.strip()]}
    out, cur = {}, None
    for line in text.splitlines():
        m = re.match(r"^##\s*(\w+)\s*$", line.strip(), re.I)
        if m and m.group(1).lower() in keys:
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


def build(results_path: Path, findings_path: Path, out_path: Path):
    r = json.loads(results_path.read_text())
    d = r["data"]
    best = r["best_model"]
    test = r["test"]
    ci = r["bootstrap_ci_95"]

    order = ["Majority class", "Hand-written rules", "Logistic regression", "Random forest", "Gradient boosting"]
    rows = []
    for name in order:
        t = test[name]
        lo, hi = ci[name]["macro_f1"]
        cls = ' class="best"' if name == best else ""
        rows.append(
            f"<tr{cls}><td>{html.escape(name)}{' *' if name == best else ''}</td>"
            f"<td>{r['validation'][name]:.3f}</td><td>{pct(t['accuracy'])}</td>"
            f"<td>{t['macro_f1']:.3f} <span class='note'>[{lo:.2f}, {hi:.2f}]</span></td>"
            f"<td>{pct(t['top1_hit_rate'])}</td><td>{t['mean_average_precision']:.3f}</td></tr>"
        )
    table = (
        "<table><tr><th>Model</th><th>Validation macro-F1</th><th>Test accuracy&dagger;</th>"
        "<th>Test macro-F1&dagger; [95% CI]</th><th>Top-1 hit&Dagger;</th><th>mAP&Dagger;</th></tr>"
        + "".join(rows)
        + "</table>"
        f"<p class='note'>* chosen on validation data only. &dagger; single-instrument test clips (n={d['n_test_single']}). "
        f"&Dagger; all test clips (n={d['n_test_excerpts']}).</p>"
    )

    lead = (
        f"I trained a few models to listen to a three-second clip of real music and name the instrument that stands out most. "
        f"On music they had never heard, the best one ({html.escape(best)}) reached a macro-F1 of {test[best]['macro_f1']:.2f} "
        f"and {pct(test[best]['accuracy'])} accuracy on clips with a single labeled instrument. A hand-written rule list, my non-AI "
        f"comparison, reached {test['Hand-written rules']['macro_f1']:.2f}, and always guessing the most common instrument reached "
        f"{test['Majority class']['macro_f1']:.2f}. The rest of this page covers how I got there, how far to trust those numbers, "
        f"and where the model still gets it wrong."
    )

    find = {}
    if findings_path.exists():
        find = parse_findings(findings_path.read_text())
    else:
        print("NOTE: writeup/findings.md not found; pages will have no commentary yet.")
    # the placeholder text shipped in findings.md starts with "(Write this"; don't publish it by accident
    for k, v in list(find.items()):
        if any(p.startswith("(Write") for p in v):
            find[k] = []
            print("NOTE: findings.md still has its placeholder text; commentary left out.")

    conf = ""
    tc = r.get("top_confusions") or []
    if tc:
        bits = [f"{c['actual']} heard as {c['predicted']} ({c['count']} clips)" for c in tc[:3]]
        conf = f"<p>The most common mix-ups for the chosen model on single-instrument test clips were " + "; ".join(bits) + ".</p>"

    importance = ""
    if (out_path.parent / "figures" / "feature_importance.png").exists():
        importance = (
            '<figure><img src="figures/feature_importance.png" alt="Feature importance">'
            "<figcaption>The audio features the random forest leaned on most.</figcaption></figure>"
        )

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
        "IMPORTANCE": importance,
        "SEED": str(r["settings"]["seed"]),
        "SR": str(r["settings"]["sample_rate"]),
    }
    for k in ("results", "rules", "failures", "data"):
        subs[f"FIND_{k}"] = paras(find.get(k, []))
    for key, val in subs.items():
        page = page.replace("{{" + key + "}}", val)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(page, encoding="utf-8")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results/results.json")
    ap.add_argument("--findings", default="writeup/findings.md")
    ap.add_argument("--out", default="docs/index.html")
    a = ap.parse_args()
    build(Path(a.results), Path(a.findings), Path(a.out))
