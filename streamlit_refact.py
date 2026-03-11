import streamlit as st
import pandas as pd
import json
import os
import time
from datetime import datetime

import streamlit as st

# st.title("Streamlit works")
# st.write("Hello world")

# --------------------------------
# CONFIG
# --------------------------------

st.set_page_config(
    page_title="Emotion Annotation Study",
    layout="centered"
)

DATA_FILE = "dataset/low_agreement_texts.csv"
SURVEY_DIR = "user_data/surveys"
SAMPLE_SIZE = 5

EMOTIONS = [
    "Anger","Boredom","Disgust","Fear",
    "Guilt","Joy","Pride","Relief",
    "Sadness","Shame","Surprise","Trust"
]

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
        validation_error=False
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

    df = pd.read_csv(DATA_FILE)

    sampled = df.sample(SAMPLE_SIZE)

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


def radio_question(label,options,key,text_id):

    state_key = f"{text_id}_{key}"

    val = st.radio(
        label,
        options,
        key=state_key
    )

    bind_response(text_id,key,val)

    return val


def scale_question(label,key,text_id):

    state_key = f"{text_id}_{key}"

    val = st.radio(
        label,
        [1,2,3,4,5],
        horizontal=True,
        key=state_key
    )

    bind_response(text_id,key,val)

    return val


def text_question(label,key,text_id):

    state_key = f"{text_id}_{key}"

    val = st.text_area(label,key=state_key)

    bind_response(text_id,key,val)

    return val

# --------------------------------
# VALIDATION
# --------------------------------

def require(values):

    if any(v in [None,""] for v in values):
        st.warning("Please answer all required questions.")
        return False

    return True

# --------------------------------
# PAGE: CONSENT
# --------------------------------

def page_consent():

    st.title("Welcome")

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

    st.title("Preparing Survey")

    create_survey_file()

    go("intro")

# --------------------------------
# PAGE: INTRO
# --------------------------------

def page_intro():

    st.title("Task Introduction")

    st.write(
        """
        You will read short texts describing personal events.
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

    st.title("Emotion Annotation")

    st.markdown(post["hidden_emo_text"])

    emotion = radio_question(
        "Which emotion did the author feel?",
        EMOTIONS,
        "emotion",
        text_id
    )

    confidence = scale_question(
        "How confident are you?",
        "confidence",
        text_id
    )

    if st.button("Next"):

        if not require([emotion,confidence]):
            return

        save_survey()

        go("scroll_dummy")

# --------------------------------
# PAGE: SCROLL RESET
# --------------------------------

def page_scroll():

    time.sleep(0.15)

    go("perspective_intro")

# --------------------------------
# PAGE: INTRO PERSPECTIVE
# --------------------------------

def page_perspective_intro():

    st.title("Perspective Taking")

    st.write(
        """
        Two annotators labeled the following text differently.
        Explain why someone might choose one label instead of the other.
        """
    )

    if st.button("Continue"):
        go("perspective")

# --------------------------------
# PAGE: PERSPECTIVE TASK
# --------------------------------

def page_perspective():

    posts = st.session_state.posts
    i = st.session_state.post_index

    post = posts[i]

    text_id = post["text_id"]

    st.progress((i+1)/len(posts))

    st.title(f"Example {i+1}/{len(posts)}")

    st.markdown(post["hidden_emo_text"])

    reason = text_question(
        "Why might annotators disagree?",
        "reason",
        text_id
    )

    ambiguity = scale_question(
        "How ambiguous is the text?",
        "ambiguity",
        text_id
    )

    difficulty = scale_question(
        "How difficult is the text?",
        "difficulty",
        text_id
    )

    if st.button("Next"):

        if not require([reason,ambiguity,difficulty]):
            return

        save_survey()

        next_post()

        if st.session_state.post_index >= len(posts):
            go("demographics")
        else:
            go("loop_dummy")

# --------------------------------
# PAGE: LOOP DUMMY
# --------------------------------

def page_loop():

    time.sleep(0.2)

    go("perspective")

# --------------------------------
# PAGE: DEMOGRAPHICS
# --------------------------------

def page_demographics():

    st.title("About You")

    age = st.text_input("Age")

    gender = st.radio(
        "Gender",
        ["Woman","Man","Non-binary","Prefer not to say"]
    )

    education = st.radio(
        "Education",
        [
            "Secondary",
            "High School",
            "Undergraduate",
            "Graduate",
            "Doctorate"
        ]
    )

    if st.button("Continue"):

        if not require([age,gender,education]):
            return

        st.session_state.survey["responses"]["age"] = age
        st.session_state.survey["responses"]["gender"] = gender
        st.session_state.survey["responses"]["education"] = education

        save_survey()

        go("feedback")

# --------------------------------
# PAGE: FEEDBACK
# --------------------------------

def page_feedback():

    st.title("Feedback")

    fb = st.text_area("Any comments?")

    if st.button("Finish"):

        st.session_state.survey["feedback"] = fb
        st.session_state.survey["end_time"] = str(datetime.now())
        st.session_state.survey["complete"] = True

        save_survey()

        go("end")

# --------------------------------
# PAGE: END
# --------------------------------

def page_end():

    st.success("Thank you for participating!")

    st.link_button(
        "Return to Prolific",
        "https://app.prolific.com/submissions/complete?cc=C7VK1WG5"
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