from random import choice
from numpy import sqrt
import streamlit as st
import pandas as pd
import json
import os
import time
import html
from datetime import datetime
from texts import *
import streamlit as st
import texts
import filelock
import streamlit.components.v1 as components

# scp streamlit_refact.py ba6jg5@141.13.235.94:/home/ba6jg5

# --------------------------------
# CONFIG
# --------------------------------

st.set_page_config(
    page_title="Emotion Annotation Study",
    layout="wide"
)

# Hide Streamlit default elements
st.markdown("""
    <style>
        #MainMenu {visibility: hidden;}
        .stDeployButton {display: hidden;}
        footer {visibility: hidden;}
            /* Remove top padding */
    .css-18e3th9 {
        padding-top: 0rem; /* Adjust this value if needed */
    }
    .css-1d391kg {
        padding-top: 0rem; /* Adjust this value for sidebar padding */
    }
    /* Argument box styling */
    .argument-box {
        background-color: #004d40; /* Dark green background for distinction */
        color: #ffffff; /* White font color */
        border: 1px solid #ccc; /* Add a border around the box */
        border-radius: 0px; 
        padding: 10px; /* Add padding inside the box */
        font-family: 'Courier New', Courier, monospace; 
        font-size: 16px; 
        line-height: 1.2; /* Adjust line spacing */
        word-wrap: break-word; /* Break words if necessary */
        overflow: visible; /* Prevent horizontal scrollbars */
        margin-bottom: 20px; /* Add space after the box */
        text-indent: 0;
        display: block; /* Ensure it behaves like a block element */
    }
    </style>
""", unsafe_allow_html=True)

st.markdown("""
    <style>
    .intro-box {
        background-color: #f5f7fa;
        border-left: 6px solid #004d40;
        padding: 18px;
        border-radius: 8px;
        margin-bottom: 25px;
        color: #1a1a1a;
    }

    /* ---- Two-panel sticky layout ---- */
    /* Let intermediate Streamlit wrappers pass sticky through.
       The actual column sticky/alignment is handled by injected JS. */
    [data-testid="stMainBlockContainer"],
    [data-testid="stAppViewBlockContainer"],
    [data-testid="stVerticalBlockBorderWrapper"],
    [data-testid="stVerticalBlock"] {
        overflow: visible !important;
    }

    .backlit-green {
        background-color: #004d40;
        color: white;
        padding: 2px 6px;
        border-radius: 4px;
        font-family: 'Courier New', Courier, monospace; 
        font-size: 16px; 
    }

    /* Radio question spacing and required-label highlighting */
    .radio-question-label {
        font-weight: 600;
        margin-bottom: 0.25rem;
    }

    .radio-question-label.missing {
        color: #d92c2c;
    }

    .question-after-spacing {
        height: 1rem;
    }

    /* Prevent Streamlit from clipping SVG images with rounded corners */
    [data-testid="stImage"] img {
        border-radius: 0 !important;
        overflow: visible !important;
    }
    </style>
    """, unsafe_allow_html=True)


DATA_FILE = "dataset/Crowdenvent/batches/batch_20_texts.csv"
DATA_FILE_LOCK = DATA_FILE + ".lock"
SURVEY_DIR = "user_data/surveys"
SAMPLE_SIZE = 20

# Set to False to show the questionnaire without visualizations next to radio buttons
SHOW_VISUALS = False

EMOTIONS = [
    "Anger","Boredom","Disgust","Fear",
    "Guilt","Joy","Pride","Relief",
    "Sadness","Shame","Surprise","Trust"
]

emotion_pos = {
    "anger":    (-0.8,  0.8),
    "boredom":  (-0.6, -0.8),
    "disgust":  (-0.9,  0.3),
    "fear":     (-0.9,  0.9),
    "guilt":    (-0.7, -0.2),
    "joy":      ( 0.9,  0.7),
    "pride":    ( 0.8,  0.4),
    "relief":   ( 0.6, -0.4),
    "sadness":  (-0.8, -0.6),
    "shame":    (-0.8, -0.3),
    "surprise": ( 0.0,  0.8),
    "trust":    ( 0.7, -0.1),
}


def emotion_distance(a, b):
    x1, y1 = emotion_pos[a]
    x2, y2 = emotion_pos[b]

    max_dist = sqrt((2)**2 + (2)**2)

    dist = sqrt((x1 - x2)**2 + (y1 - y2)**2)

    return dist / max_dist


# --------------------------------
# SESSION INITIALIZATION
# --------------------------------

def init_state():

    defaults = dict(
        page="consent",
        posts=[],
        post_index=0,
        survey=dict(responses={}, posts=[]),
        survey_path=None,
        prolific_id=None,
        validation_error=False,
        missing_required_fields=[],
        scroll_target="perspective_intro"
    )

    for k,v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

init_state()

# --------------------------------
# NAVIGATION
# --------------------------------

def go(page):
    st.session_state.page = page
    st.rerun()

def next_post():
    st.session_state.post_index += 1

# --------------------------------
# STORAGE
# --------------------------------

def save_survey():

    if st.session_state.survey_path is None:
        return

    with open(st.session_state.survey_path,"w") as f:
        json.dump(st.session_state.survey,f,indent=2)

# --------------------------------
# DATA
# --------------------------------

def sample_posts():

    with filelock.FileLock(DATA_FILE_LOCK):
        df = pd.read_csv(DATA_FILE)

        if "times_used" not in df.columns:
            df["times_used"] = 0
        else:
            df["times_used"] = df["times_used"].fillna(0)

        MAX_USES = 100
        eligible = df[df["times_used"] < MAX_USES]

        if len(eligible) < SAMPLE_SIZE:
            raise ValueError(
                f"Not enough eligible posts: {len(eligible)} available, {SAMPLE_SIZE} required."
            )

        # sample() is without replacement by default, so no post appears twice in one survey
        sampled = eligible.sample(SAMPLE_SIZE)

        # Increment times_used for the sampled rows and persist to disk
        df.loc[sampled.index, "times_used"] += 1
        df.to_csv(DATA_FILE, index=False)

    st.session_state.posts = sampled.to_dict("records")

    st.session_state.survey["posts"] = st.session_state.posts

# --------------------------------
# FILE CREATION
# --------------------------------

def create_survey_file():

    os.makedirs(SURVEY_DIR,exist_ok=True)

    pid = st.session_state.prolific_id

    existing = [f for f in os.listdir(SURVEY_DIR) if pid in f]

    path = os.path.join(
        SURVEY_DIR,
        f"{pid}_{len(existing)+1}.json"
    )

    st.session_state.survey_path = path

    sample_posts()

    save_survey()

# --------------------------------
# QUESTION COMPONENTS
# --------------------------------

def bind_response(text_id,key,value):

    if text_id not in st.session_state.survey["responses"]:
        st.session_state.survey["responses"][text_id] = {}

    st.session_state.survey["responses"][text_id][key] = value


def _is_empty(value):
    return value in [None, ""]


def _label_for_required(label, is_missing):
    if is_missing:
        return f":red[{label}]"
    return label


def _should_mark_missing(required_id, current_value):
    return (
        required_id is not None
        and st.session_state.validation_error
        and required_id in st.session_state.missing_required_fields
        and _is_empty(current_value)
    )


def render_validation_warning():
    if st.session_state.validation_error and st.session_state.missing_required_fields:
        st.warning("Please answer all required questions.")


def radio_question(label,options,key,text_id, horizontal=True, required_id=None, svg_path=None):

    state_key = f"{text_id}_{key}"
    current_value = st.session_state.get(state_key)
    is_missing = _should_mark_missing(required_id, current_value)
    missing_class = " missing" if is_missing else ""
    escaped_label = html.escape(label)

    if svg_path is not None:
        img_col, q_col = st.columns([1, 4])
        with img_col:
            st.image(svg_path)
        with q_col:
            st.markdown(
                f"<div class='radio-question-label{missing_class}'>{escaped_label}</div>",
                unsafe_allow_html=True
            )
            val = st.radio(
                label,
                options,
                key=state_key,
                index=None,
                horizontal=horizontal,
                label_visibility="collapsed"
            )
    else:
        st.markdown(
            f"<div class='radio-question-label{missing_class}'>{escaped_label}</div>",
            unsafe_allow_html=True
        )
        val = st.radio(
            label,
            options,
            key=state_key,
            index=None,
            horizontal=horizontal,
            label_visibility="collapsed"
        )

    st.markdown("<div class='question-after-spacing'></div>", unsafe_allow_html=True)

    bind_response(text_id,key,val)

    return val


def scale_question(label, key, text_id, left_value, right_value, required_id=None):
    state_key = f"{text_id}_{key}"
    current_value = st.session_state.get(state_key)
    rendered_label = _label_for_required(
        label,
        _should_mark_missing(required_id, current_value)
    )

    st.markdown(f"**{rendered_label}**")

    # Inner layout: left label | radio buttons | right label
    left, mid, right = st.columns([2, 5, 2])

    with left:
        st.markdown(
            f'<div style="text-align:right; padding-top:8px; '
            f'font-size:0.875rem; color:#555; white-space:nowrap;">{left_value}</div>',
            unsafe_allow_html=True
        )

    with mid:
        val = st.radio(
            label=label,
            options=[1, 2, 3, 4, 5],
            horizontal=True,
            key=state_key,
            index=None,
            label_visibility="collapsed"
        )

    with right:
        st.markdown(
            f'<div style="padding-top:8px; '
            f'font-size:0.875rem; color:#555; white-space:nowrap;">{right_value}</div>',
            unsafe_allow_html=True
        )

    if val is not None:
        bind_response(text_id, key, val)

    return val


def text_question(label,key,text_id, required_id=None):

    state_key = f"{text_id}_{key}"
    current_value = st.session_state.get(state_key)
    is_missing = _should_mark_missing(required_id, current_value)
    missing_class = " missing" if is_missing else ""
    escaped_label = html.escape(label)

    st.markdown(
        f"<div class='radio-question-label{missing_class}'>{escaped_label}</div>",
        unsafe_allow_html=True
    )

    val = st.text_area(label, key=state_key, label_visibility="collapsed")

    st.markdown("<div class='question-after-spacing'></div>", unsafe_allow_html=True)

    bind_response(text_id,key,val)

    return val

# --------------------------------
# VALIDATION
# --------------------------------

def require(values_by_field):

    missing_fields = [
        field_id for field_id, value in values_by_field.items()
        if _is_empty(value)
    ]

    if missing_fields:
        st.session_state.validation_error = True
        st.session_state.missing_required_fields = missing_fields
        return False

    st.session_state.validation_error = False
    st.session_state.missing_required_fields = []

    return True

# --------------------------------
# PAGE: CONSENT
# --------------------------------

def page_consent():

    _, col, _ = st.columns([1, 4, 1])
    with col:

        st.title(study_data["welcome"])
        st.subheader(study_data["welcome_subheader"])
        st.markdown(study_data["intro_text_20"])
        st.divider()
        st.markdown(study_data["warning_text"])
        st.divider()

        agree = st.checkbox("I agree to participate")

        if agree:

            pid = st.text_input("Prolific ID")

            if st.button("Continue"):

                if not pid:
                    st.error("Please enter your Prolific ID")
                    return

                st.session_state.prolific_id = pid

                st.session_state.survey["start_time"] = str(datetime.now())

                go("load")

# --------------------------------
# PAGE: LOAD
# --------------------------------

def page_load():

    _, col, _ = st.columns([1, 4, 1])
    with col:
        st.title("Preparing Survey")

    create_survey_file()

    go("intro")

# --------------------------------
# PAGE: INTRO
# --------------------------------

def page_intro():

    _, col, _ = st.columns([1, 4, 1])
    with col:

        st.title("Task Introduction")

        st.write(
            """
            This is a two-part survey. In the first part, you will learn about emotion classification. You will read a short text describing an event and identify which emotion the author felt.  
            In the second part, you will take a birds-eye view and explain why different people might have chosen different emotion labels for the same text.
            
            On the next page you will start with the first part of the survey.
            You will read a short text. We collected this text in a previous survey, where people described events that triggered a particular emotion in them.
            Don't be surprised if the text is not perfectly grammatical, or if you find that some words are missing.
            Your task is to identify which emotion the author felt.
            """
        )

        if st.button("Start"):
            go("emotion_task")

# --------------------------------
# PAGE: EMOTION TASK
# --------------------------------

def page_emotion():

    post = st.session_state.posts[st.session_state.post_index]

    text_id = post["text_id"]

    _, col, _ = st.columns([1, 4, 1])
    with col:

        st.title("Emotion Annotation")

        #st.markdown(post["hidden_emo_text"])
        st.markdown(f"""     
        The following text describes an event that occurred in the life of the author of the text:
        <div class="argument-box">{"I picked the neighbor's flowers"}
        </div>
        """, unsafe_allow_html=True)

        emotion = radio_question(
            "Which emotion did the author feel?",
            EMOTIONS,
            "emotion",
            text_id,
            horizontal=False,
            required_id="emotion"
        )

        confidence = scale_question(
            "How confident are you?",
            "confidence",
            text_id,
            left_value="Not confident",
            right_value="Very confident",
            required_id="confidence"
        )

        # st.markdown(
        # """
        # <div style="display:flex; justify-content:space-between; font-size:0.8rem; margin-bottom:-8px;">
        #     <span>Not confident</span>
        #     <span>Very confident</span>
        # </div>
        # """,
        # unsafe_allow_html=True
        # )

        if st.button("Next"):

            if not require({"emotion": emotion, "confidence": confidence}):
                st.rerun()
                return

            save_survey()

            st.session_state.scroll_target = "perspective_intro"
            go("scroll_dummy")

        render_validation_warning()

# --------------------------------
# PAGE: SCROLL RESET
# --------------------------------

def page_scroll():

    time.sleep(0.15)

    go(st.session_state.scroll_target)

# --------------------------------
# PAGE: INTRO PERSPECTIVE
# --------------------------------

def page_perspective_intro():

    _, col, _ = st.columns([1, 4, 1])
    with col:

        st.title("Perspective Taking")

        st.write(
            """
            You might have noticed that it was not easy to identify the emotion the author felt. This survey specifically focuses
            on texts where the emotion is not obvious. Different people can perceive the same event differently and therefore choose different emotion labels for the same text. 
            
            Now that you have completed the first part of the survey, we will ask you to take a birds-eye perspective.
            Your task is now to read a new text and to explain why you think different people chose different emotion labels. You will do this for twenty texts in total.
            """
        )

        if st.button("Continue"):
            go("perspective")

# --------------------------------
# PAGE: PERSPECTIVE TASK
# --------------------------------

def page_perspective():

    _svg = (lambda p: p) if SHOW_VISUALS else (lambda p: None)

    posts = st.session_state.posts
    i = st.session_state.post_index

    post = posts[i]

    text_id = post["text_id"]

    st.progress((i+1)/len(posts))

    st.title(f"Example {i+1}/{len(posts)}")

    first_text_id = st.session_state.posts[0]["text_id"]
    annotatated_emotion = st.session_state.survey["responses"].get(text_id, {}).get("emotion") \
        or st.session_state.survey["responses"][first_text_id]["emotion"]
    candidate_emotion = post["candidate_emotions"].strip("[]").replace("'", "").split(", ")

    candidate_lower = [e.lower() for e in candidate_emotion]

    # use the emotion distance function to choose the most dissimilar emotion from the candidate emotions
    display_emotion = max(candidate_lower, key=lambda e: emotion_distance(e, annotatated_emotion.lower()))

    # second emotion: most dissimilar from display_emotion
    remaining = [e for e in candidate_lower if e != display_emotion]
    second_emotion = max(remaining, key=lambda e: emotion_distance(e, display_emotion)) if remaining else display_emotion

    # make sure it is not reloaded when the user changes the radio button
    if f"display_emotion_{text_id}" not in st.session_state:
        st.session_state[f"display_emotion_{text_id}"] = display_emotion
        st.session_state[f"second_emotion_{text_id}"] = second_emotion
    else:
        display_emotion = st.session_state[f"display_emotion_{text_id}"]
        second_emotion = st.session_state[f"second_emotion_{text_id}"]

    # save display emotion with annotated answers in the survey data
    if text_id not in st.session_state.survey["responses"]:
        st.session_state.survey["responses"][text_id] = {}
    st.session_state.survey["responses"][text_id]["display_emotion"] = display_emotion
    st.session_state.survey["responses"][text_id]["second_emotion"] = second_emotion

    candidate_labels_html = (
        f'<span class="backlit-green">{display_emotion}</span>'
        f' and '
        f'<span class="backlit-green">{second_emotion}</span>'
    )

    # ── Two-column layout: intro box on the left (sticky), questions on the right ──
    left_col, right_col = st.columns([4, 6])

    with left_col:
        st.markdown(f"""
        <div class="intro-box">
        The annotators read the following text:
        <div class="argument-box">
        {post['hidden_emo_text']}
        </div>
        <br>
        The annotators chose the following labels: {candidate_labels_html}

        What are the possible reasons for choosing different labels? Please answer the following questions.
        </div>
        """, unsafe_allow_html=True)

        # JavaScript reinforcement: strip overflow blockers on intermediate Streamlit
        # containers so that CSS position:sticky on the column actually works.
        components.html("""
        <script>
        (function() {
            const parentDoc = window.parent.document;
            const parentWin = window.parent;

            function makeStickyLayout() {
                const hBlock = parentDoc.querySelector('[data-testid="stHorizontalBlock"]');
                if (!hBlock) { setTimeout(makeStickyLayout, 200); return; }

                const cols = hBlock.querySelectorAll(':scope > [data-testid="stColumn"]');
                if (cols.length < 2) { setTimeout(makeStickyLayout, 200); return; }

                const leftCol = cols[0];
                const header = parentDoc.querySelector('header[data-testid="stHeader"]');
                const headerH = header ? header.offsetHeight : 52;

                // Align flex items to top so sticky has space to operate
                hBlock.style.setProperty('align-items', 'flex-start', 'important');

                // Walk up from hBlock and remove any overflow:auto/hidden that would
                // clip the sticky element, stopping just before section[data-testid="stMain"]
                // (which is the real scroll container and must keep overflow:auto).
                let el = hBlock.parentElement;
                while (el) {
                    if (el.dataset && el.dataset.testid === 'stMain') break;
                    const ov  = parentWin.getComputedStyle(el).overflow;
                    const ovY = parentWin.getComputedStyle(el).overflowY;
                    if (ov === 'auto' || ov === 'hidden' || ovY === 'auto' || ovY === 'hidden') {
                        el.style.setProperty('overflow', 'visible', 'important');
                    }
                    el = el.parentElement;
                }

                // Apply sticky to the left column
                leftCol.style.setProperty('position', 'sticky', 'important');
                leftCol.style.setProperty('top', headerH + 'px', 'important');
                leftCol.style.setProperty('align-self', 'flex-start', 'important');
                leftCol.style.setProperty('max-height', 'calc(100vh - ' + (headerH + 20) + 'px)', 'important');
                leftCol.style.setProperty('overflow-y', 'auto', 'important');
            }

            makeStickyLayout();
            // Re-run after each Streamlit re-render (widget interaction)
            setInterval(makeStickyLayout, 500);
        })();
        </script>
        """, height=0)

    with right_col:
        key_1 = "reason_1"
        key_2 = "reason_2"
        key_3 = "reason_3"
        key_4 = "reason_4"
        key_5 = "reason_5"
        key_6 = "reason_6"
        key_7 = "reason_7"
        key_8 = "reason_8"
        key_9 = "reason_9"
        key_10 = "reason_10"
        key_11 = "reason_11"
        key_12 = "reason_12"
        key_13 = "attention_check"
        key_14 = "reason_14"

        options = [True, False]

        radio_question(f'Only one of the two emotions is plausible. One of the annotators picked a wrong label.', options, key_12, text_id=text_id, required_id=key_12, svg_path=_svg("visuals/Q11.svg"))

        radio_question('The correct label is missing from the available options, so the annotators had to choose the "least wrong" option. The available options are anger, boredom, disgust, fear, guilt, joy, pride, relief, sadness, shame, surprise and trust.', options, key_6, text_id=text_id, required_id=key_6, svg_path=_svg("visuals/Q6.svg"))

        radio_question("The text misses information that would clarify which emotion is correct.", options, key_3, text_id=text_id, required_id=key_3, svg_path=_svg("visuals/Q7.svg"))

        radio_question("The text references an entity that is not explained in the text and different context knowledge might lead to different interpretations (e.g. the name of a person or a reference to a previous post).", options, key_14, text_id=text_id, required_id=key_14, svg_path=_svg("visuals/Q8.svg"))

        radio_question("Different emotions are expressed in different parts of the text (e.g. the text expresses fear in the beginning and relief in the end).", options, key_1, text_id=text_id, required_id=key_1, svg_path=_svg("visuals/Q3.svg"))
        
        radio_question("The emotions occur simultaneously.", options, key_10, text_id=text_id, required_id=key_10, svg_path=_svg("visuals/Q2.svg"))
        
        radio_question("The text could reasonably be interpreted as expressing either emotion.", options, key_4, text_id=text_id, required_id=key_4, svg_path=_svg("visuals/Q1.svg"))

        #radio_question("The overall topic of the text aligns with one emotion, but the concrete event aligns with another emotion (e.g., the overall topic is illness but the text expresses joy).", options, key_2, text_id=text_id, required_id=key_2, svg_path=_svg("visuals/Q4.svg"))

        #radio_question('The assigned emotions are very similar to each other.', options, key_5, text_id=text_id, required_id=key_5, svg_path=_svg("visuals/Q5.svg"))

        #radio_question(f'I accidentally picked the wrong emotion.', options, key_7, text_id=text_id, required_id=key_7, svg_path=_svg("visuals/Q9.svg"))

        radio_question('This is an attention check question. Please select True.', options, key_13, text_id=text_id, required_id=key_13, svg_path=_svg("visuals/Q10.svg"))

        radio_question('The disagreement is primarily due to differences in annotators\' backgrounds, personalities, or values.', options, key_8, text_id=text_id, required_id=key_8, svg_path=_svg("visuals/Q12.svg"))

        #radio_question('The disagreement between labels reflects differences in personality between the annotators.', options, key_9, text_id=text_id, required_id=key_9, svg_path=_svg("visuals/Q13.svg"))

        #radio_question('The disagreement between labels reflects different moral values between the annotators.', options, key_11, text_id=text_id, required_id=key_11, svg_path=_svg("visuals/Q14.svg"))

        plausible_options = [e for e in EMOTIONS if e.lower() != annotatated_emotion.lower()]
        st.markdown("**Which of the following emotions seem plausible to you for the text?**")
        plausible_emotions = []
        num_cols = 4
        rows = [plausible_options[i:i+num_cols] for i in range(0, len(plausible_options), num_cols)]
        for row in rows:
            cols = st.columns(num_cols)
            for col, opt in zip(cols, row):
                state_key_opt = f"{text_id}_plausible_{opt}"
                if col.checkbox(opt, key=state_key_opt):
                    plausible_emotions.append(opt)
        none_key = f"{text_id}_plausible_none"
        if st.checkbox("None of the emotions are plausible", key=none_key):
            plausible_emotions = []
            bind_response(text_id, "plausible_emotions", "none")
        else:
            bind_response(text_id, "plausible_emotions", plausible_emotions)

        ambiguity = scale_question(
            "How ambiguous is the text?",
            "ambiguity",
            text_id,
            left_value="Not ambiguous",
            right_value="Very ambiguous",
            required_id="ambiguity"
        )

        confidence = scale_question(
            "How confident are you in your judgement of the reasons for disagreement?",
            "confidence",
            text_id,
            left_value="Not confident",
            right_value="Very confident",
            required_id="confidence"
        )

        # other_info = text_question(
        #     f"What additional information would be necessary to be absolutely certain about the emotion?",
        #     "other_info",
        #     text_id,
        #     required_id="other_info"
        # )

        # reason = text_question(
        #     f"In your own words, explain why a person could have chosen {display_emotion} rather than {second_emotion}.",
        #     "reason",
        #     text_id,
        #     required_id="reason"
        # )

        if st.button("Next"):

            if not require({
                "reason_1": st.session_state.survey["responses"][text_id].get("reason_1"),
                #"reason_2": st.session_state.survey["responses"][text_id].get("reason_2"),
                "reason_3": st.session_state.survey["responses"][text_id].get("reason_3"),
                "reason_4": st.session_state.survey["responses"][text_id].get("reason_4"),
                #"reason_5": st.session_state.survey["responses"][text_id].get("reason_5"),
                "reason_6": st.session_state.survey["responses"][text_id].get("reason_6"),
                #"reason_7": st.session_state.survey["responses"][text_id].get("reason_7"),
                "reason_8": st.session_state.survey["responses"][text_id].get("reason_8"),
                #"reason_9": st.session_state.survey["responses"][text_id].get("reason_9"),
                "reason_10": st.session_state.survey["responses"][text_id].get("reason_10"),
                #"reason_11": st.session_state.survey["responses"][text_id].get("reason_11"),
                "reason_12": st.session_state.survey["responses"][text_id].get("reason_12"),
                "attention_check": st.session_state.survey["responses"][text_id].get("attention_check"),
                "reason_14": st.session_state.survey["responses"][text_id].get("reason_14"),
                #"plausible_emotions": st.session_state.survey["responses"][text_id].get("plausible_emotions"),
                #"reason": reason,
                "ambiguity": ambiguity,
                "confidence": confidence
                #"other_info": other_info,
            }):
                st.rerun()
                return

            save_survey()

            next_post()

            if st.session_state.post_index >= len(posts):
                go("demographics")
            else:
                go("loop_dummy")

        render_validation_warning()

# --------------------------------
# PAGE: LOOP DUMMY
# --------------------------------

def page_loop():

    st.session_state.scroll_target = "perspective"
    go("scroll_dummy")

# --------------------------------
# PAGE: DEMOGRAPHICS
# --------------------------------

def page_demographics():

    _, col, _ = st.columns([1, 4, 1])
    with col:

        st.title("About You")

        age = st.text_input(_label_for_required("Age", _should_mark_missing("age", st.session_state.get("age"))), key="age")

        gender = st.radio(
            _label_for_required(
                "With which gender do you identify?",
                _should_mark_missing("gender", st.session_state.get("gender"))
            ),
            ["Woman", "Man", "Gender Variant / Non-Conforming / Non-binary"],
            key="gender",
            index=None
        )

        education = st.radio(
            _label_for_required(
                "What is the highest level of education you completed?",
                _should_mark_missing("education", st.session_state.get("education"))
            ),
            [
                "No formal qualification",
                "Secondary Education",
                "High School",
                "Undegraduate degree (BA/BSc/other)",
                "Graduate degree (MA/MSc/MPhil/other)",
                "Doctorate degree (PhD/other)"],
                key="education",
                index=None

        )

        if st.button("Continue"):

            if not require({"age": age, "gender": gender, "education": education}):
                st.rerun()
                return

            st.session_state.survey["responses"]["age"] = age
            st.session_state.survey["responses"]["gender"] = gender
            st.session_state.survey["responses"]["education"] = education

            save_survey()

            go("feedback")

        render_validation_warning()

# --------------------------------
# PAGE: FEEDBACK
# --------------------------------

def page_feedback():

    _, col, _ = st.columns([1, 4, 1])
    with col:

        st.title("Feedback")

        fb = st.text_area("Please help us improve by sharing any feedback you have about the survey. For example, were there any questions that were unclear to you? Was there anything that was difficult to understand? Do you have any suggestions for improvement?")

        import random
        if "captcha_nums" not in st.session_state:
            st.session_state.captcha_nums = (random.randint(1, 9), random.randint(1, 9))
        a, b = st.session_state.captcha_nums
        captcha_answer = st.text_input(f"Anti-spam check: what is {a} + {b}?")

        if st.button("Finish"):

            if captcha_answer.strip() != str(a + b):
                st.error("Incorrect answer to the anti-spam check. Please try again.")
                return

            st.session_state.survey["feedback"] = fb
            st.session_state.survey["end_time"] = str(datetime.now())
            st.session_state.survey["complete"] = True

            save_survey()

            go("end")

# --------------------------------
# PAGE: END
# --------------------------------

def page_end():

    _, col, _ = st.columns([1, 4, 1])
    with col:

        st.success("Thank you for participating!")

        st.link_button(
            "Return to Prolific",
            "https://app.prolific.com/submissions/complete?cc=C16QGZDS"
        )

# --------------------------------
# ROUTER
# --------------------------------

PAGES = {
    "consent":page_consent,
    "load":page_load,
    "intro":page_intro,
    "emotion_task":page_emotion,
    "scroll_dummy":page_scroll,
    "perspective_intro":page_perspective_intro,
    "perspective":page_perspective,
    "loop_dummy":page_loop,
    "demographics":page_demographics,
    "feedback":page_feedback,
    "end":page_end
}

# --------------------------------
# EXECUTION
# --------------------------------

PAGES[st.session_state.page]()