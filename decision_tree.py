"""Streamlit tool: traverse the annotation decision tree for each low-agreement text.

Run: streamlit run decision_tree.py
Labels are appended to decision_tree_labels.csv.

To enable researcher downloads, set a strong `download_password` in Streamlit
Community Cloud app settings > Secrets (or in .streamlit/secrets.toml locally):
    download_password = "your-long-random-password"
Never commit the secrets file. The sidebar download contains all annotations.
The password is not a substitute for access controls or durable storage; the
local CSV can disappear when the hosted app is restarted or redeployed. Treat
download links as sensitive: possession of a link may grant access.
"""
import ast
import csv
import hmac
import html
import os
import shutil

import pandas as pd
import streamlit as st
from streamlit.errors import StreamlitSecretNotFoundError

if tuple(int(p) for p in st.__version__.split(".")[:2]) < (1, 51):
    st.error(f"This app needs Streamlit >= 1.51 (found {st.__version__}). "
             "Upgrade with: pip install -U streamlit")
    st.stop()

# ============================== SETTINGS: EDIT THIS BLOCK ==============================
# 1) Input file: any CSV (the full files or a subset you saved yourself).
DATA = "app_data/low_agreement_texts_manually_labeled_updated.csv"
#DATA = "app_data/goemotions_final_subset_with_text_id.csv"

# 2) Output file for the labels. Use a different file per input file so labels don't get mixed up.
OUT = "decision_tree_labels_new.csv"
# OUT = "decision_tree_labels_goemotions.csv"

# 3) Column names in the input file. Defaults match the two files above, so you only need to
#    change these for a differently structured file.
#    TEXT_COL: shown text | CANDIDATES_COL: list of candidate emotions, e.g. "['joy', 'anger']"
#    ID_COL: unique id per row (used to remember which texts are done)
COLUMN_SETS = [  # the first set whose columns all exist in the file is used
    {"TEXT_COL": "hidden_emo_text", "CANDIDATES_COL": "candidate_emotions", "ID_COL": "Index"},
    {"TEXT_COL": "text", "CANDIDATES_COL": "emotion_labels", "ID_COL": "text_id"},
]

# 4) Optional subsets (None = use everything). Applied after loading the input file.
MAX_TEXTS = None        # e.g. 50 -> only the first 50 texts
ONLY_IDS = None         # e.g. [834, 1393, 1661] -> only rows whose ID_COL value is in this list
RANDOM_SAMPLE = 100    # e.g. 100 -> random sample of 100 texts (applied after ONLY_IDS, before MAX_TEXTS)
RANDOM_SEED = 43        # keep fixed so the same sample is drawn on every restart; change for a new sample
# =======================================================================================

KINDS = ["Information", "Noise"]
KIND_HELP = {
    "Information": "Predominantly: Different emotion interpretation of the **same event**",
    "Noise": "Predominantly:  \nData Quality, Label Quality, Annotator Error",
}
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


def infer_kind(sel):
    """Infer kind based on selected category or leaf.
    Information: when Annotator Identity category or its leaves are selected
    Noise: when any other category/leaf is selected or when plausible == "No"
    """
    if IDENTITY in sel["cats"]:
        return "Information"
    elif any(leaf in ALL_CATEGORIES[IDENTITY] for leaf in sel["leaves"]):
        return "Information"
    elif sel["plausible"] == "No" or sel["cats"] or sel["leaves"]:
        return "Noise"
    return None


def validate_selection_on_path_change(sel):
    """Ensure selections remain valid when the path changes (inferred kind changes)."""
    kind = infer_kind(sel)
    if kind == "Information":
        # only the Yes -> Yes -> Annotator Identity path stays valid
        if sel["plausible"] == "No":
            sel["plausible"] = None
        if sel["misses"] == "No" or sel["plausible"] is None:
            sel["misses"] = None
        sel["cats"] = [c for c in sel["cats"] if c == IDENTITY] if sel["misses"] else []
        sel["leaves"] = [x for x in sel["leaves"] if x in ALL_CATEGORIES[IDENTITY]] if sel["cats"] else []
    elif kind == "Noise":
        sel["cats"] = [c for c in sel["cats"] if c != IDENTITY]
        sel["leaves"] = [x for x in sel["leaves"] if x not in ALL_CATEGORIES[IDENTITY]]


@st.cache_data
def load(path, max_texts, only_ids, random_sample, random_seed):
    df = pd.read_csv(path)
    for cols in COLUMN_SETS:
        if all(c in df.columns for c in cols.values()):
            break
    else:
        raise ValueError(f"{path} has none of the expected column sets {COLUMN_SETS}; edit COLUMN_SETS.")
    df = df.drop_duplicates(cols["ID_COL"]).reset_index(drop=True)
    if only_ids is not None:
        df = df[df[cols["ID_COL"]].isin(only_ids)].reset_index(drop=True)
    if random_sample is not None:
        df = df.sample(n=min(random_sample, len(df)), random_state=random_seed).reset_index(drop=True)
    if max_texts is not None:
        df = df.head(max_texts)
    # normalise to the names used by the rest of the app and the output CSV
    df["Index"] = df[cols["ID_COL"]]
    df["hidden_emo_text"] = df[cols["TEXT_COL"]]
    df["candidate_emotions"] = df[cols["CANDIDATES_COL"]]
    if "text_id" not in df.columns:
        df["text_id"] = df["Index"]
    return df


def labeled_ids():
    if not os.path.exists(OUT):
        return set()
    return set(pd.read_csv(OUT)["Index"].astype(int))


def download_labels():
    with st.sidebar.expander("Researcher: download annotations"):
        try:
            password = st.secrets.get("download_password")
        except StreamlitSecretNotFoundError:
            password = None
        if not isinstance(password, str) or not password:
            st.info("Downloads are disabled. Configure download_password in Streamlit secrets.")
            return
        entered = st.text_input("Download password", type="password", key="download_password_input")
        if not entered:
            return
        if not hmac.compare_digest(entered.encode("utf-8"), password.encode("utf-8")):
            st.error("Incorrect download password.")
            return
        try:
            with open(OUT, "rb") as file:
                data = file.read()
        except FileNotFoundError:
            st.info("No annotations have been saved yet.")
            return
        except OSError as exc:
            st.error(f"Could not read the annotation file: {exc}")
            return
        st.caption("Refresh before downloading to include the latest annotations.")
        st.button("Refresh download")
        st.download_button("Download annotations CSV", data=data, file_name=os.path.basename(OUT),
                           mime="text/csv", on_click="ignore")


ID_COLUMNS = ["annotator", "Index", "text_id", "hidden_emo_text", "candidate_emotions"]
FLAG_COLUMNS = (["information", "noise", "either_emotion_plausible", "text_misses_information", ERROR]
                + [c for c in ALL_CATEGORIES] + [leaf for ls in ALL_CATEGORIES.values() for leaf in ls])
COLUMNS = ID_COLUMNS + FLAG_COLUMNS + ["difficulty", "comment"]


def flags(plausible, misses, cats, leaves):
    """0/1 value per flag column; plausible/misses may be None (unanswered -> 0).
    Infer information/noise from selected category/leaves:
    Information: when Annotator Identity category or its leaves are selected
    Noise: when any other category/leaf is selected or when plausible == "No"
    """
    # Create temp sel dict to use infer_kind function
    temp_sel = {"cats": list(cats), "leaves": list(leaves), "plausible": plausible}
    kind = infer_kind(temp_sel)
    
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
    if not rows or header == COLUMNS:
        return
    backup, n = OUT.replace(".csv", "_old_format.csv"), 1
    while os.path.exists(backup):
        n += 1
        backup = OUT.replace(".csv", f"_old_format_{n}.csv")
    shutil.copy(OUT, backup)
    legacy = "information" not in header
    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, COLUMNS, restval="")
        w.writeheader()
        for r in rows:
            if not legacy:  # only new columns are missing
                w.writerow(r)
                continue
            split = lambda k: [x for x in (r.get(k) or "").split(";") if x]
            out = {k: r.get(k, "") for k in ID_COLUMNS}
            # plausible value determines information/noise
            plausible = r.get("plausible")
            out.update(flags(plausible, r.get("misses_information") or None, split("categories"), split("labels")))
            if not plausible:
                out["information"] = out["noise"] = ""  # not asked back then
            w.writerow(out)


def save(row, annotator, st_, difficulty, comment):
    migrate_old_labels()
    new = not os.path.exists(OUT)
    out = {"annotator": annotator, "Index": row["Index"], "text_id": row["text_id"],
           "hidden_emo_text": row["hidden_emo_text"], "candidate_emotions": row["candidate_emotions"]}
    out.update(flags(st_["plausible"], st_["misses"], st_["cats"], st_["leaves"]))
    out.update(difficulty=difficulty, comment=comment.strip())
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
    st.session_state.sel = {"plausible": None, "misses": None, "cats": [], "leaves": []}


def pick(field, value):
    sel = st.session_state.sel
    sel[field] = None if sel[field] == value else value
    if field == "plausible":
        sel["misses"], sel["cats"], sel["leaves"] = None, [], []
        validate_selection_on_path_change(sel)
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
    kind = infer_kind(sel)
    error = sel["plausible"] == "No"
    identity = IDENTITY in sel["cats"]
    info, noise = kind == "Information", kind == "Noise"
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
    df = load(DATA, MAX_TEXTS, tuple(ONLY_IDS) if ONLY_IDS is not None else None,
              RANDOM_SAMPLE, RANDOM_SEED)
    annotator = st.sidebar.text_input("Annotator ID", "annotator_1")
    download_labels()
    if "pos" not in st.session_state:
        reset(df)
    st.sidebar.write(f"Labeled: {len(labeled_ids())} / {len(df)}")
    if st.session_state.pos is None:
        st.success("All texts labeled.")
        return
    
    st.markdown("## Why do annotators disagree?")
    st.divider()
    
    with st.expander("📋 Annotation Instructions"):
        st.markdown("""
### Why do annotators disagree?

Read the text and the emotion labels. Each label stands for one emotion that at least one annotator chose. The order in which the labels are displayed is random. Labels were assigned by the annotators for the **emotion expressed in the text**. They are **not** for consequences of the described event, reactions to the described event or emotions that the author might have felt before or after.

### Definitions

**Information:** Predominantly different interpretation of the same event.

**Noise:** Predominantly other sources, like label ambiguity, text ambiguity, references, annotator error

**Similar Labels:** Emotions have a significant overlap. E.g., both emotions are positive or negative or one emotion is a subset of the other (pride and joy, shame and sadness).

**At the same time:** Some emotions rarely occur by themselves. Surprise is often either positive or negative, e.g. joy+surprise and sadness+surprise

### Edge Case Examples

**Text:** `"This isn't the guy who built the railroads here."` 
**Emotions:** `curiosity, disapproval, neutral`  
<span style='color: #2d7a3e; font-weight: bold;'>✓ Correct Label:</span> Reference to unknown entity  
<span style='color: #c41e3a; font-weight: bold;'>✗ Wrong Label:</span> Information  
**Explanation:** We do not know what railroads refer to. When a word is not understandable and the understanding makes a difference for the emotional content this is "Reference". Only when the text itself is understandable, but a personal judgement of the text leads to different emotions, then it is "Information".

---

**Text:** `"Please boycott them! I would like shorter queques."` 
**Emotions:** `anger, embarrassment, gratitude, loss`  
<span style='color: #2d7a3e; font-weight: bold;'>✓ Correct Label:</span> Missing Label  
<span style='color: #c41e3a; font-weight: bold;'>✗ Wrong Label:</span> Information  
**Explanation:** Humorous intent, sarcasm or jokes of any kind are not covered by the emotion label sets of GoEmotion and CrowdENvent. This is why we annotate missing label whenever something is a joke

---

**Text:** `"I am appalled by what they did"` 
**Emotions:** `shame, sadness, guilt`  
<span style='color: #2d7a3e; font-weight: bold;'>✓ Correct Label:</span> Labels similar, at the same time  
<span style='color: #c41e3a; font-weight: bold;'>✗ Wrong Label:</span> Reference to unknown entity  
**Explanation:** There is a reference to some unknown event, but this does not impact the emotional interpretation of the text. The text can be understood as expressing negative emotions even without knowing what exactly the author refers to. This means the disagreement is not caused by the reference, but by the similar labels sadness and shame. We only label "Reference" when the reference is necessary to make a decision about the emotional meaning.

---

**Text:** `"Speaking at my nan's funeral"` 
**Emotions:** `sadness, pride`  
<span style='color: #2d7a3e; font-weight: bold;'>✓ Correct label:</span> Topic vs. event, at the same time  
<span style='color: #c41e3a; font-weight: bold;'>✗ Wrong label:</span> one after another  
**Explanation:** The overall topic of death and funeral is sad, but the event itself, i.e. taking an important role in a family event can be associated with pride. This is not a chain of events where the first one is sad and the other one is associated with pride.
        """, unsafe_allow_html=True)
    
    st.divider()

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

    sel = st.session_state.sel
    error = sel["plausible"] == "No"
    tree_component(data=tree_html(sel), key="tree", on_picked_change=on_pick)

    st.divider()
    n = st.session_state.text_no
    st.markdown("**How difficult was it to label this text?**")
    left, mid, right = st.columns([1.2, 3, 1.2], vertical_alignment="center")
    left.markdown("<div style='text-align:right'>very easy</div>", unsafe_allow_html=True)
    with mid:
        difficulty = st.segmented_control("Difficulty", [1, 2, 3, 4, 5], key=f"difficulty-{n}",
                                          label_visibility="collapsed", width="stretch")
    right.markdown("very difficult")
    comment = st.text_area("Comment (optional)", key=f"comment-{n}")
    ready = (error or bool(sel["leaves"])) and difficulty is not None
    left, right = st.columns(2)
    if left.button("Save & next", type="primary", disabled=not ready, use_container_width=True):
        if error:
            sel["leaves"] = [ERROR]
        save(row, annotator, sel, difficulty, comment)
        reset(df)
        st.rerun()
    if right.button("Skip text", use_container_width=True):
        reset(df, skip=True)
        st.rerun()


main()
