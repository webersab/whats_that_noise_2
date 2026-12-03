"""Streamlit tool: traverse the annotation decision tree for each low-agreement text.

Run: streamlit run decision_tree.py
Labels are appended to decision_tree_labels.csv.
"""
import ast
import csv
import html
import os
import shutil

import pandas as pd
import streamlit as st

DATA = "dataset/Crowdenvent/low_agreement_texts_manually_labeled_updated.csv"
OUT = "decision_tree_labels.csv"

KINDS = ["Information", "Noise"]
PLAUSIBLE = ["Yes", "No"]
MISSES = ["Yes", "No"]
ERROR = "Annotator Error"
IDENTITY = "Annotator Identity"
# category -> leaves; which categories are reachable depends on the "Text misses information" answer
CATEGORIES = {
    "Yes": {
        IDENTITY: ["Different life experience", "Difference in personality", "Difference in moral values"],
        "Missing external reference": ["Reference to unknown entity", "Reference to previous post"],
    },
    "No": {
        "Label uncertainty": ["Labels are similar", "Correct label is missing"],
        "Temporal Ambiguity": ["One after another", "At the same time", "Topic vs. event"],
    },
}
ALL_CATEGORIES = {c: l for d in CATEGORIES.values() for c, l in d.items()}


@st.cache_data
def load():
    df = pd.read_csv(DATA)
    return df.drop_duplicates("Index").reset_index(drop=True)


def labeled_ids():
    if not os.path.exists(OUT):
        return set()
    return set(pd.read_csv(OUT)["Index"].astype(int))


ID_COLUMNS = ["annotator", "Index", "text_id", "hidden_emo_text", "candidate_emotions"]
FLAG_COLUMNS = (["information", "noise", "either_emotion_plausible", "text_misses_information", ERROR]
                + [c for c in ALL_CATEGORIES] + [leaf for ls in ALL_CATEGORIES.values() for leaf in ls])
COLUMNS = ID_COLUMNS + FLAG_COLUMNS


def flags(kind, plausible, misses, cats, leaves):
    """0/1 value per flag column; kind/plausible/misses may be None (unanswered -> 0)."""
    f = dict.fromkeys(FLAG_COLUMNS, 0)
    f["information"] = int(kind == "Information")
    f["noise"] = int(kind == "Noise")
    f["either_emotion_plausible"] = int(plausible == "Yes")
    f["text_misses_information"] = int(misses == "Yes")
    f[ERROR] = int(plausible == "No")
    for name in list(cats) + list(leaves):
        if name in f:
            f[name] = 1
    return f


def migrate_old_labels():
    """Convert label files written in earlier formats to the 0/1 column format (old file is kept as a backup)."""
    if not os.path.exists(OUT):
        return
    with open(OUT, newline="") as f:
        reader = csv.DictReader(f)
        header, rows = reader.fieldnames or [], list(reader)
    if not rows or "information" in header:
        return
    shutil.copy(OUT, OUT.replace(".csv", "_old_format.csv"))
    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, COLUMNS)
        w.writeheader()
        for r in rows:
            split = lambda k: [x for x in (r.get(k) or "").split(";") if x]
            out = {k: r.get(k, "") for k in ID_COLUMNS}
            out.update(flags(r.get("information_or_noise") or None, r.get("plausible") or None,
                             r.get("misses_information") or None, split("categories"), split("labels")))
            if not r.get("information_or_noise"):
                out["information"] = out["noise"] = ""  # not asked back then
            w.writerow(out)


def save(row, annotator, st_):
    migrate_old_labels()
    new = not os.path.exists(OUT)
    out = {"annotator": annotator, "Index": row["Index"], "text_id": row["text_id"],
           "hidden_emo_text": row["hidden_emo_text"], "candidate_emotions": row["candidate_emotions"]}
    out.update(flags(st_["kind"], st_["plausible"], st_["misses"], st_["cats"], st_["leaves"]))
    with open(OUT, "a", newline="") as f:
        w = csv.DictWriter(f, COLUMNS)
        if new:
            w.writeheader()
        w.writerow(out)


def reset(df, skip=False):
    done = labeled_ids()
    skipped = st.session_state.setdefault("skipped", set())
    if skip:
        skipped.add(st.session_state.pos)
    todo = [i for i in range(len(df)) if int(df.loc[i, "Index"]) not in done]
    fresh = [i for i in todo if i not in skipped]
    if not fresh and todo:
        skipped.clear()
        fresh = todo
    st.session_state.pos = fresh[0] if fresh else None
    st.session_state.text_no = st.session_state.get("text_no", 0) + 1
    st.session_state.sel = {"kind": None, "plausible": None, "misses": None, "cats": [], "leaves": []}


def on_kind():
    sel = st.session_state.sel
    sel["kind"] = st.session_state[f"kind-{st.session_state.text_no}"]
    keep_identity = sel["kind"] == "Information"
    drop_identity = sel["kind"] == "Noise"
    if keep_identity:
        # only the Yes -> Yes -> Annotator Identity path stays valid
        if sel["plausible"] == "No":
            sel["plausible"] = None
        if sel["misses"] == "No" or sel["plausible"] is None:
            sel["misses"] = None
        sel["cats"] = [c for c in sel["cats"] if c == IDENTITY] if sel["misses"] else []
        sel["leaves"] = [x for x in sel["leaves"] if x in ALL_CATEGORIES[IDENTITY]] if sel["cats"] else []
    elif drop_identity:
        sel["cats"] = [c for c in sel["cats"] if c != IDENTITY]
        sel["leaves"] = [x for x in sel["leaves"] if x not in ALL_CATEGORIES[IDENTITY]]


def pick(field, value):
    sel = st.session_state.sel
    sel[field] = None if sel[field] == value else value
    if field == "plausible":
        sel["misses"], sel["cats"], sel["leaves"] = None, [], []
    elif field == "misses":
        sel["cats"], sel["leaves"] = [], []


def toggle(field, value, parent=None):
    sel = st.session_state.sel
    if value in sel[field]:
        sel[field].remove(value)
        if field == "cats":
            sel["leaves"] = [x for x in sel["leaves"] if x not in ALL_CATEGORIES[value]]
    else:
        sel[field].append(value)


# --- graph layout (pixels on a fixed canvas, modelled on the annotation-steps diagram) ---
W, H = 1180, 560
NODE = {  # id: (x, y, w, h)
    "plaus": (0, 250, 130, 84), "p:Yes": (146, 271, 56, 42), "p:No": (37, 352, 56, 42),
    "err": (0, 432, 130, 64),
    "misses": (218, 250, 130, 84), "m:Yes": (364, 271, 56, 42), "m:No": (261, 352, 56, 42),
}
ROW_Y = {IDENTITY: 85, "Missing external reference": 205, "Label uncertainty": 335, "Temporal Ambiguity": 475}
CAT_X, CAT_W, LEAF_X, LEAF_W, LEAF_H, LEAF_GAP = 470, 150, 665, 160, 60, 14
for cat, cy in ROW_Y.items():
    NODE[f"c:{cat}"] = (CAT_X, cy - 40, CAT_W, 80)
    for i, leaf in enumerate(ALL_CATEGORIES[cat]):
        NODE[f"l:{leaf}"] = (LEAF_X + i * (LEAF_W + LEAF_GAP), cy - 52, LEAF_W, LEAF_H)
TITLES = {"plaus": "Either emotion is plausible?", "misses": "Text misses information?", "err": ERROR}


def anchor(nid, side):
    x, y, w, h = NODE[nid]
    return {"r": (x + w, y + h / 2), "l": (x, y + h / 2), "b": (x + w / 2, y + h), "t": (x + w / 2, y)}[side]


def edges():
    es = [("plaus", "r", "p:Yes", "l"), ("p:Yes", "r", "misses", "l"), ("plaus", "b", "p:No", "t"),
          ("p:No", "b", "err", "t"), ("misses", "r", "m:Yes", "l"), ("misses", "b", "m:No", "t")]
    for cat, leaves in ALL_CATEGORIES.items():
        branch = "m:Yes" if cat in CATEGORIES["Yes"] else "m:No"
        es.append((branch, "r" if branch == "m:Yes" else "r", f"c:{cat}", "l"))
        for leaf in leaves:
            es.append((f"c:{cat}", "r", f"l:{leaf}", "b"))
    return es


def tree_html(sel):
    """Return the diagram HTML. State per node: selected / off (unreachable)."""
    error = sel["plausible"] == "No"
    identity = IDENTITY in sel["cats"]
    info, noise = sel["kind"] == "Information", sel["kind"] == "Noise"
    state = {"plaus": ("on", True), "err": ("sel" if error else "off", False)}
    state["misses"] = ("off" if sel["plausible"] != "Yes" else "on", True)
    for v in PLAUSIBLE:
        state[f"p:{v}"] = ("off" if info and v == "No" else "sel" if sel["plausible"] == v else "on", True)
    for v in MISSES:
        off_m = sel["plausible"] != "Yes" or (info and v == "No")
        state[f"m:{v}"] = ("sel" if sel["misses"] == v else ("off" if off_m else "on"), True)
    for branch, cats in CATEGORIES.items():
        for cat, leaves in cats.items():
            off = (sel["misses"] != branch or (identity and cat != IDENTITY)
                   or (info and cat != IDENTITY) or (noise and cat == IDENTITY))
            state[f"c:{cat}"] = ("off" if off else "sel" if cat in sel["cats"] else "on", True)
            for leaf in leaves:
                loff = off or cat not in sel["cats"]
                state[f"l:{leaf}"] = ("off" if loff else "sel" if leaf in sel["leaves"] else "on", True)
    # the "plausible" question node and its yes/no pair are always reachable; "No" also blocks the rest
    svg = []
    for a, sa, b, sb in edges():
        (x1, y1), (x2, y2) = anchor(a, sa), anchor(b, sb)
        live = state[a][0] != "off" and state[b][0] != "off"
        chosen = state[a][0] == "sel" and state[b][0] == "sel"
        if sa == "r" and sb == "l":
            d = f"M{x1},{y1} C{x1 + 40},{y1} {x2 - 40},{y2} {x2},{y2}"
        elif sb == "b":
            d = f"M{x1},{y1} C{x1 + 90},{y1 + 10} {x2 - 30},{y2 + 60} {x2},{y2}"
        else:
            d = f"M{x1},{y1} L{x2},{y2}"
        cls = "edge " + ("chosen" if chosen else "live" if live else "")
        svg.append(f'<path class="{cls}" d="{d}"/>')
    nodes = []
    for nid, (x, y, w, h) in NODE.items():
        kind, clickable = state[nid]
        if nid in TITLES:
            label = TITLES[nid]
        else:
            label = nid.split(":", 1)[1]
        color = ("answer" if nid[:2] in ("p:", "m:") else "question" if nid in TITLES and nid != "err"
                 else "cat" if nid.startswith("c:") else "")
        if nid == "err" or nid.startswith("l:"):
            color = "green" if label in ALL_CATEGORIES[IDENTITY] else "orange"
        click = ' data-id="%s"' % nid if kind != "off" and nid not in TITLES else ""
        mark = "✓ " if kind == "sel" and nid != "err" else ""
        nodes.append(f'<div class="node {color} {kind}"{click} style="left:{x}px;top:{y}px;width:{w}px;height:{h}px">'
                     f'{mark}{label}</div>')
    return (f'<div class="canvas" style="width:{W}px;height:{H}px"><svg width="{W}" height="{H}">'
            + "".join(svg) + "</svg>" + "".join(nodes) + "</div>")


COMPONENT_CSS = """
.canvas{position:relative;margin:0;font-family:Helvetica,Arial,sans-serif;margin:0 auto}
svg{position:absolute;left:0;top:0}
.edge{fill:none;stroke:#cfcfcf;stroke-width:1.6}
.edge.live{stroke:#222}
.edge.chosen{stroke:#1d4ed8;stroke-width:3}
.node{position:absolute;box-sizing:border-box;border-radius:12px;display:flex;align-items:center;
 justify-content:center;text-align:center;font-size:16px;line-height:1.15;padding:4px;font-weight:500;
 color:#000;transition:opacity .15s}
.node.question,.node.cat,.node.answer{background:#000;color:#fff}
.node.answer{border-radius:2px}
.node.green{background:#62dd37}
.node.orange{background:#ffab00}
.node.off{opacity:.2}
.node[data-id]{cursor:pointer}
.node[data-id]:hover{filter:brightness(1.3)}
.node.sel{outline:4px solid #1d4ed8;outline-offset:2px;font-weight:700}
.node.question.sel,.node.cat.sel,.node.answer.sel{background:#1d4ed8}
"""
COMPONENT_JS = """
export default function(component) {
  const { data, setTriggerValue, parentElement } = component;
  let wrap = parentElement.querySelector('.tree-wrap');
  if (!wrap) {
    wrap = document.createElement('div');
    wrap.className = 'tree-wrap';
    parentElement.appendChild(wrap);
  }
  wrap.innerHTML = data;
  const canvas = wrap.querySelector('.canvas');
  const fit = () => {
    const k = Math.min(1, wrap.clientWidth / canvas.offsetWidth);
    canvas.style.transformOrigin = 'top left';
    canvas.style.transform = `scale(${k})`;
    wrap.style.height = `${canvas.offsetHeight * k}px`;
  };
  fit();
  window.removeEventListener('resize', wrap._fit);
  wrap._fit = fit;
  window.addEventListener('resize', fit);
  wrap.querySelectorAll('[data-id]').forEach((el) => {
    el.onclick = () => setTriggerValue('picked', el.getAttribute('data-id'));
  });
}
"""
tree_component = st.components.v2.component("decision_tree_graph", css=COMPONENT_CSS, js=COMPONENT_JS)


def on_pick():
    kind, _, value = st.session_state.tree.picked.partition(":")
    field = {"p": "plausible", "m": "misses", "c": "cats", "l": "leaves"}[kind]
    (toggle if kind in ("c", "l") else pick)(field, value)


def main():
    st.set_page_config(page_title="Decision tree labeling", layout="wide")
    df = load()
    annotator = st.sidebar.text_input("Annotator ID", "annotator_1")
    if "pos" not in st.session_state:
        reset(df)
    st.sidebar.write(f"Labeled: {len(labeled_ids())} / {len(df)}")
    if st.session_state.pos is None:
        st.success("All texts labeled.")
        return
    row = df.loc[st.session_state.pos]

    try:
        cands = ast.literal_eval(row["candidate_emotions"])
    except (ValueError, SyntaxError):
        cands = [row["candidate_emotions"]]
    st.html(
        '<div style="font-size:1.1rem;line-height:1.5;color:inherit;font-family:inherit">'
        f'<p><b>Text:</b> {html.escape(str(row["hidden_emo_text"]))}</p>'
        f'<p><b>Candidate emotions:</b> {html.escape(", ".join(cands))}</p></div>'
    )
    st.divider()

    st.markdown("**Is this information or noise?**")
    st.segmented_control("Is this information or noise?", KINDS, key=f"kind-{st.session_state.text_no}",
                         on_change=on_kind, label_visibility="collapsed")
    sel = st.session_state.sel
    error = sel["plausible"] == "No"
    tree_component(data=tree_html(sel), key="tree", on_picked_change=on_pick)

    st.divider()
    ready = sel["kind"] is not None and (error or bool(sel["leaves"]))
    left, right = st.columns(2)
    if left.button("Save & next", type="primary", disabled=not ready, use_container_width=True):
        if error:
            sel["leaves"] = [ERROR]
        save(row, annotator, sel)
        reset(df)
        st.rerun()
    if right.button("Skip text", use_container_width=True):
        reset(df, skip=True)
        st.rerun()


main()
