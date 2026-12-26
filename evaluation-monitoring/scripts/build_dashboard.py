"""Builds dashboard.html from the files in results/. No server and no external assets."""
import html, json
import numpy as np
from common import RESULTS, ROOT
R = lambda n: json.loads((RESULTS / f"{n}.json").read_text())
val, real, rel, sim, live, over = (R(n) for n in ("evaluator_validation", "evaluators_on_real_answers", "release_evaluation", "monitoring_simulation", "live_demo", "overhead"))
pct = lambda v: "–" if v is None else f"{v:.0%}"
def table(head, rows, num_from=1):
    c = lambda t, i, tag: f'<{tag}{" class=num" if i >= num_from else ""}>{t}</{tag}>'
    return ("<div class=scroll><table><thead><tr>" + "".join(c(h, i, "th") for i, h in enumerate(head)) + "</tr></thead><tbody>" +
            "".join("<tr>" + "".join(c(x, i, "td") for i, x in enumerate(r)) + "</tr>" for r in rows) + "</tbody></table></div>")
def bar(share, label, tip):
    return f'<span class=bar data-tip="{html.escape(tip)}"><i style="width:{max(share, .01) * 110:.0f}px"></i>{label}</span>'

NAMES = {"normal": "Baseline", "model_swap": "Candidate A: smaller model", "bad_index": "Candidate B: broken search index"}
rows = []
for k, name in NAMES.items():
    s = rel[k]["summary"]; g = rel[k].get("gate")
    state = "Reference" if not g else ("✓ Passed" if g["passed"] else '<b class=crit>✕&nbsp;Blocked</b>')
    rows.append([name, bar(s["correct"], pct(s["correct"]), f"95% interval {s['correct_ci95'][0]:.0%} to {s['correct_ci95'][1]:.0%}"),
                 pct(s["correct_answerable"]), pct(s["declined_unanswerable"]), pct(s["retrieval_hit_at_3"]), pct(s["mean_groundedness"]), f"{s['latency_p50_s']:.1f} s", f"{s['latency_p95_s']:.1f} s", state])
releases = table(["Release", "Correct (64 questions)", "Correct when answerable", "Declined when it should", "Right article found", "Judged supported", "Median time", "p95 time", "Gate"], rows)

EV = {"judge:qwen3-1.7b": "LLM judge (Qwen3 1.7B)", "lexical_support": "Word overlap", "number_support": "Number check", "judge:smollm2-1.7b": "LLM judge (SmolLM2 1.7B)"}
rows = []
for k, name in EV.items():
    m, r = val["evaluators"][k], real.get(k)
    rows.append([name, bar(m["f1"], f"{m['f1']:.2f}", f"95% interval {m['f1_ci95'][0]:.2f} to {m['f1_ci95'][1]:.2f}"), f"{m['precision']:.2f}", f"{m['recall']:.2f}", f"{m['kappa']:.2f}",
                 *([f"{r['f1']:.2f}", f"{r['kappa']:.2f}"] if r else ["not run", "not run"])])
evaluators = table(["Evaluator", f"F1, held-out labels (n={val['n_test']})", "Precision", "Recall", "Kappa", f"F1, real answers (n={real['judge:qwen3-1.7b']['n']})", "Kappa, real answers"], rows)

faults = {k: v for k, v in sim["faults"].items() if k != "No fault"}
top = max(v["median_requests_to_alert"] or 0 for v in faults.values())
detection = table(["Injected fault", "Runs detected", "Median requests to first alert", "90th percentile"],
    [[k, pct(v["detected"]), bar(v["median_requests_to_alert"] / top, f"{v['median_requests_to_alert']:.0f}", f"Expected rule {v['expected_rule']} fired in {v['expected_rule_fired']:.0%} of runs"),
      f"{v['p90_requests_to_alert']:.0f}"] for k, v in sorted(faults.items(), key=lambda x: x[1]["median_requests_to_alert"])])

# Live run: rolling share of questions whose right article was found, with alert spans underneath on the same x axis.
W, L, PW, H = 860, 150, 690, 150
reqs, n = live["requests"], len(live["requests"])
X = lambda i: L + PW * i / n
Y = lambda v: 20 + H * (1 - v)
known = [(i + 1, r["hit"]) for i, r in enumerate(reqs) if r["hit"] is not None]
pts = [(i, float(np.mean([h for _, h in known[max(0, j - 9): j + 1]]))) for j, (i, _) in enumerate(known) if j >= 4]
lanes = list(dict.fromkeys(a["rule"] for a in live["alerts"]))
bottom = 20 + H + 34 + 26 * len(lanes)
svg, start = [], 0
for name, size in live["phases"].items():
    if name == "broken index":
        svg.append(f'<rect class=band x="{X(start):.1f}" y=4 width="{X(start + size) - X(start):.1f}" height="{bottom - 4}"/>')
    svg.append(f'<text x="{X(start) + 6:.1f}" y=15>{name}</text>'); start += size
for v in (0, .5, 1):
    svg.append(f'<line class=grid x1={L} x2={L + PW} y1="{Y(v)}" y2="{Y(v)}"/><text class=end x={L - 8} y="{Y(v) + 4}">{v:.0%}</text>')
svg.append('<polyline class=line points="' + " ".join(f"{X(i):.1f},{Y(v):.1f}" for i, v in pts) + '"/>')
svg += [f'<circle class=hit cx="{X(i):.1f}" cy="{Y(v):.1f}" r=7 data-tip="Request {i}: right article found for {v:.0%} of the last 10"/>' for i, v in pts]
svg.append(f'<text class=end x={L - 8} y="{20 + H + 22}">Alerts open</text>')
for j, rule in enumerate(lanes):
    y = 20 + H + 34 + 26 * j
    svg.append(f'<text class=end x={L - 8} y="{y + 12}">{rule}</text>')
    for a in (a for a in live["alerts"] if a["rule"] == rule):
        end = a["closed_at"] or n
        svg.append(f'<rect class="alert {a["severity"]}" x="{X(a["opened_at"]):.1f}" y={y} width="{max(X(end) - X(a["opened_at"]), 4):.1f}" height=14 rx=3 data-tip="{rule} ({a["severity"]}): opened at request {a["opened_at"]}, {"closed at " + str(a["closed_at"]) if a["closed_at"] else "still open at the end"}"/>')
for t in range(0, n + 1, 20):
    svg.append(f'<text class=mid x="{X(t):.1f}" y="{bottom + 16}">{t}</text>')
svg.append(f'<text class=mid x="{L + PW / 2}" y="{bottom + 34}">Request number</text>')
chart = f'<div class=scroll><svg viewBox="0 0 {W} {bottom + 42}" width={W} role=img aria-label="Share of questions with the right article found, and open alerts, by request">{"".join(svg)}</svg></div>'
alerts = table(["Alert", "Severity", "Opened at request", "Closed at request"], [[a["rule"], a["severity"], a["opened_at"], a["closed_at"] or "open at end"] for a in live["alerts"]], 2)

j = val["evaluators"]["judge:qwen3-1.7b"]
tiles = [(pct(rel["normal"]["summary"]["correct"]), "baseline answers correct"), (f"{j['f1']:.2f}", "judge F1 on held-out labels"),
         (f"{sum(v['detected'] == 1 for v in faults.values())} of {len(faults)}", "fault types caught in every run"),
         (f"{sim['false_alarm_share_per_200_clean_requests']:.1%}", "of 200-request clean stretches had a false alarm"), (f"{over['tracing_ms_median']:.2f} ms", "tracing cost per request")]
(ROOT / "dashboard.html").write_text(f"""<!doctype html><html lang=en><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1"><title>LLM evaluation and monitoring</title><style>
:root{{color-scheme:light;--bg:#fff;--ink:#191919;--soft:#666;--line:#e4e4e4;--blue:#257de0;--warn:#fbb315;--crit:#dc3c3d;--band:#f4f4f4}}
@media(prefers-color-scheme:dark){{:root{{color-scheme:dark;--bg:#191919;--ink:#efefef;--soft:#9c9c9c;--line:#383838;--blue:#338ced;--band:#252525}}}}
body{{background:var(--bg);color:var(--ink);font:15px/1.5 system-ui,sans-serif;max-width:1040px;margin:32px auto;padding:0 20px}}h1{{font-size:24px;margin:0}}h2{{font-size:17px;margin:36px 0 4px}}p{{color:var(--soft);margin:4px 0 12px;max-width:75ch}}
.tiles{{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:20px;margin:24px 0}}.tiles b{{display:block;font-size:26px;font-weight:600}}.tiles span{{color:var(--soft);font-size:13px}}
.scroll{{overflow-x:auto}}table{{border-collapse:collapse;width:100%;font-size:14px}}th{{text-align:left;font-weight:500;color:var(--soft);font-size:13px;vertical-align:bottom}}th,td{{padding:7px 12px 7px 0;border-bottom:1px solid var(--line)}}.num{{font-variant-numeric:tabular-nums}}.crit{{color:var(--ink)}}
.bar{{display:inline-flex;align-items:center;gap:8px;white-space:nowrap}}.bar i{{height:12px;background:var(--blue);border-radius:0 4px 4px 0}}
svg text{{fill:var(--soft);font-size:12px}}.end{{text-anchor:end}}.mid{{text-anchor:middle}}.grid{{stroke:var(--line)}}.band{{fill:var(--band)}}.line{{fill:none;stroke:var(--blue);stroke-width:2;stroke-linejoin:round}}.hit{{fill:transparent}}.hit:hover{{fill:var(--blue)}}.alert.critical{{fill:var(--crit)}}.alert.warning{{fill:var(--warn)}}
.key{{font-size:13px;color:var(--soft)}}.key i{{display:inline-block;width:10px;height:10px;border-radius:2px;margin:0 5px 0 12px}}
#tip{{position:fixed;display:none;background:var(--ink);color:var(--bg);padding:5px 9px;border-radius:5px;font-size:13px;pointer-events:none;max-width:280px}}</style>
<h1>LLM evaluation and monitoring</h1><p>Sample application: a billing assistant for a fictional company, running small open models on a 4-core CPU. All articles, questions and faults are synthetic.</p>
<div class=tiles>{"".join(f"<div><b>{a}</b><span>{b}</span></div>" for a, b in tiles)}</div>
<h2>Live run over HTTP</h2><p>{n} questions sent to the running service. The search index was broken part way through and then restored. The line shows whether the right article was found for the last 10 answerable questions; the monitor does not see this, it has to infer the fault. The later high_latency warning was a false alarm: the judge shares the CPU with the app and slowed some replies.</p>
{chart}<div class=key><i style="background:var(--crit);margin-left:0"></i>critical alert<i style="background:var(--warn)"></i>warning alert</div>{alerts}
<h2>Release gate</h2><p>Each candidate is compared with the baseline question by question. It is blocked when a metric falls by more than 5 points and the 95% interval of the change excludes zero.</p>{releases}
<h2>Can the evaluators be trusted?</h2><p>Each evaluator flags unsupported answers. Cut-offs were chosen on one half of the labelled answers and scored on the other. The last two columns compare the flags with a reference-fact check on real model answers.</p>{evaluators}
<h2>How quickly faults are noticed</h2><p>{sim['runs_per_fault']} simulated traffic runs per fault, replaying recorded model answers: 200 normal requests, then up to 200 with the fault. Times count only the runs where the fault was detected.</p>{detection}
<div id=tip></div><script>const t=document.getElementById('tip');document.addEventListener('mousemove',e=>{{const m=e.target.closest('[data-tip]');t.style.display=m?'block':'none';if(m){{t.textContent=m.dataset.tip;t.style.left=Math.min(e.clientX+12,innerWidth-290)+'px';t.style.top=e.clientY+14+'px'}}}})</script></html>""")
print("dashboard.html written")
