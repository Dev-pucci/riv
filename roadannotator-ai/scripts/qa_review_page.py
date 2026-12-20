#!/usr/bin/env python3
"""Build data/qa/review.html: one card per QA finding, for a reviewer to mark real / not an error / unsure.

The page is a single local file (no server, nothing uploaded). Images are read from data/qa/<uuid>/crops/ next to it,
so open it from that folder. Verdicts are saved in the browser as you go and exported with the Export button to
review_results.json; put that file in data/qa/ and run scripts/qa_review_page.py score to get the share of findings
that were real, per check.

Usage: python scripts/qa_review_page.py          build the page (after qa_checks.py run and qa_gallery.py --single)
       python scripts/qa_review_page.py score [file]   summarise data/qa/review_results.json (or another file there)

If data/qa/review_results_ai.json exists (verdicts by an AI reviewer, not a person), each card shows that opinion and
the camera photo it was based on. It never counts as the reviewer's own verdict.
"""
import html
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_road_maps import DATA  # noqa: E402

# Verified originals the user shared (owner/dataset), for the "open in Segments.ai" link.
SOURCES = {
    "e49bde56-63ff-4ff6-97ed-ffbb1b0ab1e0": "rivian/LTD_batch_072126",
    "50f2e7ce-83df-4210-a05a-719e289636a2": "rivian/LTD_batch_070326-updated",
    "01c58e7d-0600-4fc4-a5f4-3ab1c746b327": "rivian/LTD_batch_072726",
    "748ec91b-0dd4-465b-8348-4159a9713562": "rivian/LTD_batch_072726",
}

HOW_TO_JUDGE = {
    "height": "Right panel: does the red label line follow the grey road points? A label far above or below the road, "
              "or flat on a slope, is real.",
    "offset_from_paint": "Is the red line beside the paint rather than on it? Two parallel stripes with the label on "
                         "one of them is not an error.",
    "no_paint_under_line": "Is there really no paint under the red line? Worn or hidden paint the labeller inferred "
                           "correctly is not an error (it should then be marked estimated).",
    "paint_line_without_label": "Is the magenta dashed line near the x real lane paint that should have a lane_line? "
                                "Crosswalk bars, arrows, parking marks and curbs are not.",
    "fill_looks_dashed": "Is the line really dashed (regular gaps) or solid with gaps from traffic hiding it?",
    "fill_looks_solid": "Is the line really solid?",
    "object_height": "Right panel: is the object clearly above or below the road? Compare with the labels right beside it.",
    "part_offset_from_paint": "Is part of the line beside the paint rather than on it? A dark strip or curb is not paint.",
    "box_without_points": "Is there anything in the LiDAR or photo where this box is drawn?",
    "colour_contradicts_photo": "What colour is the paint in the photos? The evidence says what the photo shows (yellow, "
                                "not yellow, or white dashes with black paint after each one = other).",
    "line_beside_centre_not_linked": "The line runs along this lane centre. Should it be linked as its boundary?",
    "drawn_twice": "Are these two objects the same line?",
    "part_of_solid_line_not_solid": "Look along the stretch named in the evidence (metres from the line's start): is it "
                                     "dashed or unpainted there, while the rest is solid? Then the line should be split.",
    "dash_length_contradicts_photo": "Are the dashes short (about 1 m) or ordinary (about 3 m)? Compare with the fill value.",
    "box_drawn_twice": "Is there one sign or light here, or two plates stacked on the same pole?",
    "light_state_incomplete": "In the frames listed, is the light visible? Then every bulb needs a state.",
    "light_lone_labelled_frame": "Is this one frame labelled on purpose, far from the light's other labelled frames?",
    "sign_or_light_without_label": "The photo (frame and box in the evidence) shows a sign or light here, seen again at the "
                                   "same spot in several photos. Is it one Rivian wants labelled? Billboards, shop signs "
                                   "and signs for the other direction usually are not. The model's reading is only a hint.",
    "light_colour_contradicts_photo": "In the frames listed, which lamp is lit in the photo? Compare with the bulb colours "
                                      "labelled for those frames.",
    "boundary_not_beside_centre": "Does the linked line run beside the lane centre? If not, the link is extraneous.",
}

PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Lane QA review</title>
<style>
  :root { --bg:#f6f6f4; --card:#fff; --ink:#1d1d1b; --muted:#6b6b66; --line:#e2e2dc; --real:#b42318; --no:#1f7a3a; --unsure:#9a6700; --focus:#2457c5; }
  @media (prefers-color-scheme: dark) { :root { --bg:#161615; --card:#1f1f1d; --ink:#ececea; --muted:#a3a39d; --line:#33332f; --real:#f0776a; --no:#5ccf86; --unsure:#e3b341; --focus:#7aa2ff; } img { filter: brightness(.92); } }
  * { box-sizing: border-box; }
  body { margin:0; font:14px/1.45 system-ui, -apple-system, "Segoe UI", sans-serif; background:var(--bg); color:var(--ink); }
  header { position:sticky; top:0; z-index:5; background:var(--bg); border-bottom:1px solid var(--line); padding:12px 20px; display:flex; flex-wrap:wrap; gap:10px 18px; align-items:center; }
  h1 { font-size:16px; margin:0 12px 0 0; }
  select, button, textarea { font:inherit; color:inherit; }
  select, button { background:var(--card); border:1px solid var(--line); border-radius:6px; padding:5px 9px; cursor:pointer; }
  button:hover { border-color:var(--muted); }
  .progress { color:var(--muted); font-variant-numeric:tabular-nums; }
  .bar { width:160px; height:6px; background:var(--line); border-radius:3px; overflow:hidden; }
  .bar > i { display:block; height:100%; background:var(--focus); width:0; }
  main { max-width:1180px; margin:0 auto; padding:16px 20px 80px; }
  .intro { color:var(--muted); margin:4px 0 16px; max-width:900px; }
  .card { background:var(--card); border:1px solid var(--line); border-radius:10px; margin:0 0 14px; display:grid; grid-template-columns:minmax(0, 1fr) 330px; overflow:hidden; scroll-margin-top:80px; }
  .card.focus { outline:2px solid var(--focus); outline-offset:-1px; }
  .card img { width:100%; display:block; background:#fff; }
  .side { padding:12px 14px; border-left:1px solid var(--line); display:flex; flex-direction:column; gap:8px; }
  .tag { font-weight:600; }
  .meta { color:var(--muted); font-size:12.5px; }
  .judge { font-size:12.5px; background:var(--bg); border-radius:6px; padding:7px 9px; }
  table { border-collapse:collapse; font-size:12.5px; }
  td { padding:1px 8px 1px 0; vertical-align:top; }
  td:first-child { color:var(--muted); white-space:nowrap; }
  .verdicts { display:flex; gap:6px; }
  .verdicts button { flex:1; }
  .verdicts button.on[data-v=real] { background:var(--real); border-color:var(--real); color:#fff; }
  .verdicts button.on[data-v=no] { background:var(--no); border-color:var(--no); color:#fff; }
  .verdicts button.on[data-v=unsure] { background:var(--unsure); border-color:var(--unsure); color:#fff; }
  textarea { width:100%; min-height:44px; resize:vertical; background:var(--bg); border:1px solid var(--line); border-radius:6px; padding:6px; }
  a { color:var(--focus); }
  .conf-high { color:var(--real); } .conf-medium { color:var(--unsure); } .conf-low { color:var(--muted); }
  kbd { border:1px solid var(--line); border-bottom-width:2px; border-radius:4px; padding:0 4px; font-size:12px; }
  @media (max-width: 900px) { .card { grid-template-columns:1fr; } .side { border-left:0; border-top:1px solid var(--line); } }
</style>
</head>
<body>
<header>
  <h1>Lane QA review</h1>
  <label>Task <select id="f-task"><option value="">all</option></select></label>
  <label>Check <select id="f-check"><option value="">all</option></select></label>
  <label>Show <select id="f-state"><option value="">all</option><option value="todo">not reviewed</option><option value="done">reviewed</option></select></label>
  <span class="progress" id="progress"></span><span class="bar"><i id="bar"></i></span>
  <button id="export">Export verdicts</button>
  <label><button id="import-btn" type="button">Import</button><input id="import" type="file" accept=".json" hidden></label>
</header>
<main>
  <p class="intro">Each card is one finding from the automatic checks on a <b>verified</b> label. Mark whether it is a real
  annotation error. Left: top-down 20 m crop (grey = LiDAR paint, green = lane lines, blue = curbs/edges/barriers,
  dotted = lane centres, <b style="color:red">red = flagged</b>, magenta dashed = predicted lane lines). Right: height of the
  flagged line against the road under it. Keys: <kbd>j</kbd>/<kbd>k</kbd> next/previous, <kbd>1</kbd> real,
  <kbd>2</kbd> not an error, <kbd>3</kbd> unsure, <kbd>n</kbd> note. Verdicts save in this browser; use
  <b>Export verdicts</b> when done and save the file as <code>review_results.json</code> in this folder.</p>
  <div id="cards"></div>
</main>
<script id="data" type="application/json">__DATA__</script>
<script>
const D = JSON.parse(document.getElementById('data').textContent);
const KEY = 'lane-qa-review-v1:' + D.built;
let V = JSON.parse(localStorage.getItem(KEY) || '{}');
const save = () => localStorage.setItem(KEY, JSON.stringify(V));
const esc = s => String(s).replace(/[&<>"]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
const cards = document.getElementById('cards');
const fTask = document.getElementById('f-task'), fCheck = document.getElementById('f-check'), fState = document.getElementById('f-state');
[...new Set(D.items.map(x => x.task))].forEach(t => fTask.add(new Option(t.slice(0, 8), t)));
[...new Set(D.items.map(x => x.check))].sort().forEach(c => fCheck.add(new Option(c, c)));

function render() {
  cards.innerHTML = D.items.map(x => {
    const v = V[x.id] || {};
    const ev = Object.entries(x.evidence).map(([k, val]) => `<tr><td>${esc(k)}</td><td>${esc(JSON.stringify(val))}</td></tr>`).join('');
    return `<section class="card" id="${x.id}" data-task="${x.task}" data-check="${x.check}">
      <div><img loading="lazy" src="${x.img}" alt="crop for finding ${esc(x.id)}">
      ${x.camera ? `<img loading="lazy" src="${x.camera}" alt="camera photo for finding ${esc(x.id)}">` : ''}</div>
      <div class="side">
        <div class="tag">${esc(x.issue_tag)}</div>
        <div class="meta">${esc(x.check)} · <span class="conf-${x.confidence}">${esc(x.confidence)} confidence</span><br>
          task ${x.task.slice(0, 8)} · finding #${x.n} · tracks ${esc(x.tracks.join(', ') || '—')}<br>
          position x ${x.position[0]}, y ${x.position[1]}, z ${x.position[2]}</div>
        <table>${ev}</table>
        <div class="judge">${esc(x.how)}</div>
        ${x.ai ? `<div class="judge"><b>AI opinion: ${({real: 'real error', no: 'not an error', unsure: 'unsure'})[x.ai.verdict]}.</b> ${esc(x.ai.note)}</div>` : ''}
        <a href="${x.link}" target="_blank" rel="noopener">Open sample in Segments.ai</a>
        <div class="verdicts">
          <button data-v="real" class="${v.verdict === 'real' ? 'on' : ''}">Real error</button>
          <button data-v="no" class="${v.verdict === 'no' ? 'on' : ''}">Not an error</button>
          <button data-v="unsure" class="${v.verdict === 'unsure' ? 'on' : ''}">Unsure</button>
        </div>
        <textarea placeholder="Note (optional)">${esc(v.note || '')}</textarea>
      </div></section>`;
  }).join('');
  filter();
}
function filter() {
  for (const c of cards.children) {
    const done = !!(V[c.id] && V[c.id].verdict);
    c.hidden = (fTask.value && c.dataset.task !== fTask.value) || (fCheck.value && c.dataset.check !== fCheck.value)
      || (fState.value === 'todo' && done) || (fState.value === 'done' && !done);
  }
  const n = Object.values(V).filter(v => v.verdict).length;
  document.getElementById('progress').textContent = `${n} of ${D.items.length} reviewed`;
  document.getElementById('bar').style.width = (100 * n / D.items.length) + '%';
}
cards.addEventListener('click', e => {
  const b = e.target.closest('.verdicts button'); if (!b) return;
  setVerdict(b.closest('.card'), b.dataset.v);
});
cards.addEventListener('input', e => {
  if (e.target.tagName !== 'TEXTAREA') return;
  const id = e.target.closest('.card').id;
  V[id] = Object.assign(V[id] || {}, {note: e.target.value}); save();
});
function setVerdict(card, v) {
  const cur = V[card.id] || {};
  cur.verdict = cur.verdict === v ? undefined : v; cur.at = new Date().toISOString();
  V[card.id] = cur; save();
  card.querySelectorAll('.verdicts button').forEach(b => b.classList.toggle('on', b.dataset.v === cur.verdict));
  filter();
}
let focusIdx = -1;
const visible = () => [...cards.children].filter(c => !c.hidden);
function focusCard(i) {
  const vs = visible(); if (!vs.length) return;
  focusIdx = Math.max(0, Math.min(vs.length - 1, i));
  document.querySelectorAll('.card.focus').forEach(c => c.classList.remove('focus'));
  vs[focusIdx].classList.add('focus'); vs[focusIdx].scrollIntoView({block: 'start', behavior: 'smooth'});
}
document.addEventListener('keydown', e => {
  if (e.target.tagName === 'TEXTAREA' || e.target.tagName === 'SELECT') { if (e.key === 'Escape') e.target.blur(); return; }
  const vs = visible(), cur = vs[focusIdx];
  if (e.key === 'j') focusCard(focusIdx + 1);
  else if (e.key === 'k') focusCard(focusIdx - 1);
  else if (cur && '123'.includes(e.key) && e.key.length === 1) {
    setVerdict(cur, {1: 'real', 2: 'no', 3: 'unsure'}[e.key]);
    if (fState.value !== 'todo') focusCard(focusIdx + 1); else focusCard(focusIdx);
  } else if (cur && e.key === 'n') { e.preventDefault(); cur.querySelector('textarea').focus(); }
});
[fTask, fCheck, fState].forEach(s => s.addEventListener('change', () => { focusIdx = -1; filter(); }));
document.getElementById('export').onclick = () => {
  const out = {built: D.built, exported: new Date().toISOString(),
    verdicts: D.items.map(x => ({id: x.id, task: x.task, n: x.n, issue_tag: x.issue_tag, check: x.check,
      tracks: x.tracks, confidence: x.confidence, verdict: (V[x.id] || {}).verdict || null, note: (V[x.id] || {}).note || ''}))};
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([JSON.stringify(out, null, 1)], {type: 'application/json'}));
  a.download = 'review_results.json'; a.click(); URL.revokeObjectURL(a.href);
};
document.getElementById('import-btn').onclick = () => document.getElementById('import').click();
document.getElementById('import').onchange = async e => {
  const f = e.target.files[0]; if (!f) return;
  const r = JSON.parse(await f.text());
  for (const v of r.verdicts || []) if (v.verdict || v.note) V[v.id] = {verdict: v.verdict || undefined, note: v.note || ''};
  save(); render();
};
render();
</script>
</body>
</html>
"""


def same(task, f):
    """Identity of a finding across runs: its number changes when the checks change."""
    return (task, f["check"], tuple(f["tracks"]) or tuple(f["position"]))


def build():
    items = []
    ai_file = DATA / "qa" / "review_results_ai.json"
    ai = {same(v["task"], v): v for v in json.loads(ai_file.read_text(encoding="utf-8"))["verdicts"]} if ai_file.exists() else {}
    for fp in sorted((DATA / "qa").glob("*/findings.json")):
        u = fp.parent.name
        for n, f in enumerate(json.loads(fp.read_text(encoding="utf-8"))):
            img = f"{u}/crops/{n:03d}.png"
            if not (DATA / "qa" / img).exists():
                raise SystemExit(f"missing {img}: run scripts/qa_gallery.py --single first")
            a = ai.get(same(u, f))
            cam = f"{u}/camera_ai_review/{a['n']:03d}.jpg" if a else ""
            items.append({"ai": {"verdict": a["verdict"], "note": a["note"].replace("AI review: ", "", 1)} if a else None,
                          "camera": cam if cam and (DATA / "qa" / cam).exists() else None, "id": f"{u[:8]}-{n:03d}", "task": u, "n": n, "img": img, "issue_tag": f["issue_tag"],
                          "check": f["check"], "tracks": f["tracks"], "confidence": f["confidence"],
                          "position": f["position"], "evidence": {k: v for k, v in f["evidence"].items() if k not in ("start", "end")},
                          "how": HOW_TO_JUDGE.get(f["check"], "Check the link or attribute in Segments.ai against the rule in the evidence."),
                          "link": f"https://app.segments.ai/{SOURCES.get(u, '')}/samples/{u}/ground-truth"})
    built = max(fp.stat().st_mtime for fp in (DATA / "qa").glob("*/findings.json"))
    data = json.dumps({"built": str(int(built)), "items": items}).replace("</", "<\\/")
    out = DATA / "qa" / "review.html"
    out.write_text(PAGE.replace("__DATA__", data), encoding="utf-8")
    print(f"{out} ({len(items)} findings)")


def score(name="review_results.json"):
    r = json.loads((DATA / "qa" / name).read_text(encoding="utf-8"))
    if r.get("reviewer"):
        print("Reviewer:", r["reviewer"])
    by = {}
    for v in r["verdicts"]:
        k = (v["issue_tag"], v["check"])
        s = by.setdefault(k, {"real": 0, "no": 0, "unsure": 0, None: 0})
        s[v["verdict"]] += 1
    print(f"{'issue tag / check':62} real  not  unsure  unreviewed  share real (of judged)")
    for (tag, check), s in sorted(by.items()):
        judged = s["real"] + s["no"]
        share = f"{s['real'] / judged:.0%}" if judged else "-"
        print(f"{html.unescape(tag + ' / ' + check):62} {s['real']:4} {s['no']:4} {s['unsure']:6} {s[None]:10}  {share}")


if __name__ == "__main__":
    score(*sys.argv[2:3]) if sys.argv[1:2] == ["score"] else build()
