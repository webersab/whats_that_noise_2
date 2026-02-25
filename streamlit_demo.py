import streamlit as st
import streamlit.components.v1 as components
import pandas as pd
from datetime import datetime
import random
import json
from PIL import Image
import base64
from texts import *
import os
import time
import base64
from datetime import datetime
import random
import re

# Set up the Streamlit page configuration
st.set_page_config(page_title="Disagreement in Emotion Annotation", layout="centered", initial_sidebar_state="collapsed")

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


js = '''
<script>
    var body = window.parent.document.querySelector(".main");
    console.log(body);
    body.scrollTop = 0;
</script>
'''

def safe_radio(label: str, state_key: str):
    value = st.session_state["survey"]["responses"][text_id][state_key]

    index = (
        options.index(value)
        if value in options
        else None  # no preselection
    )

    st.session_state["survey"]["responses"][text_id][state_key] = st.radio(
        label=label,
        options=options,
        format_func=lambda x: labels[x],
        index=index,
        horizontal=True,
        key=f"{text_id}_{state_key}"
    )


def load_study_file(prolific_id):
    """
    Check for existing survey files for the given Prolific ID and handle user interaction.

    Args:
        prolific_id (str): The user's Prolific ID.
    """
    directory = "user_data/surveys/"
    required_items = {"complete"}  # Replace with actual keys
    found_files = []
    incomplete_files = []
    
    # Ensure the directory exists
    if not os.path.exists(directory):
        os.makedirs(directory)
    
    # Search for files containing the Prolific ID in the name
    for filename in os.listdir(directory):
        if prolific_id in filename and filename.endswith(".json"):
            filepath = os.path.join(directory, filename)
            found_files.append(filepath)
            
            # Check file completeness
            with open(filepath, "r") as f:
                data = json.load(f)
            if not required_items.issubset(data.keys()):
                incomplete_files.append(filepath)
    
    # Prompt user based on file search results
    if incomplete_files:
        st.write("Incomplete survey(s) found. Would you like to load your previous survey or start a new survey?")
        for filepath in incomplete_files:
            if st.button(f"Load {os.path.basename(filepath)}"):
                with open(filepath, "r") as f:
                    st.session_state["survey"] = json.load(f)
                st.session_state["posts"] = st.session_state.survey["posts"]
                st.session_state["survey_path"] = filepath
                st.session_state.page += 1
                st.rerun()
                return
        if st.button("Start new survey"):
            create_new_file(prolific_id, len(found_files)+1, directory)
            st.session_state.page += 1
            st.rerun()
    elif found_files:
        create_new_file(prolific_id, len(found_files)+1, directory)
        st.session_state.page += 1
        st.rerun()
    else:
        create_new_file(prolific_id, 1, directory)
        st.session_state.page += 1
        st.rerun()

def create_new_file(prolific_id, study_number, directory):
    """
    Create a new survey file for the given Prolific ID.

    Args:
        prolific_id (str): The user's Prolific ID.
        directory (str): The directory to store survey files.
    """
    new_file_path = os.path.join(directory, f"{prolific_id}_{study_number}.json")
    st.session_state["survey_path"] = new_file_path
    sample_data(prolific_id, survey_sample_size)
    st.session_state["survey"]["posts"] = st.session_state.posts
    save_survey()

def save_survey():
        with open(st.session_state.survey_path, 'w') as f:
            json.dump(st.session_state.survey, f, indent=4)

def sample_data(prolific_id, sample_size):
    """
    Sample data from data_file without duplicates and avoid rows already annotated by the user.

    Args:
        prolific_id (str): The user's Prolific ID.
        sample_size (int): The number of rows to sample.

    Returns:
        None. Saves sampled rows to `st.session_state.posts` and updates the CSV file.
    """
    data_file = "dataset/low_agreement_texts.csv"
    surveys_dir = "user_data/surveys/"
        

    # Ensure the CSV file exists
    if not os.path.exists(data_file):
        st.error(f"{data_file} not found.")
        return
    
    # Load data from CSV
    data = pd.read_csv(data_file)
    if "Index" not in data.columns:
        st.error("'Index' column missing in the CSV file.")
        return

    # Gather already annotated post_ids from previous surveys
    annotated_posts = set()
    for filename in os.listdir(surveys_dir):
        if prolific_id in filename and filename.endswith(".json"):
            filepath = os.path.join(surveys_dir, filename)
            with open(filepath, "r") as f:
                survey_data = json.load(f)
                if isinstance(survey_data, list):  # Ensure the survey data is a list of dictionaries
                    annotated_posts.update(entry.get("Index") for entry in survey_data if "Index" in entry)

    # Filter rows that are not duplicates and not already annotated
    available_data = data[~data["Index"].isin(annotated_posts)].copy()
    if available_data.empty:
        st.error("No more data available for annotation.")
        return

    # Sample rows
    selected_rows = []
    while len(selected_rows) < sample_size:
        if available_data.empty:
            st.error(f"Not enough unused rows to sample {sample_size} posts.")
            break

        row = available_data.sample(1).iloc[0]
        selected_rows.append(row)
        available_data = available_data[available_data["Index"] != row["Index"]]

    # Save selected rows to session_state
    st.session_state["posts"] = [row.to_dict() for row in selected_rows]
    st.session_state["post_counter"] = sample_size

    # Remove selected rows from the original CSV
    data = data[~data["Index"].isin([row["Index"] for row in selected_rows])]
    data.to_csv(data_file, index=False)
    
    st.success(f"{len(selected_rows)} posts sampled and saved to session state.")


def next_back_buttons(post_complete = False, validation_keys = [], text_id = ""):
    # Use st.columns to align buttons on the same line
    col1, col2, col3 = st.columns([1, 8, 1])  # Adjust column proportions
    
    with col1:  # This column will contain the "Back" button
        back_button = st.button(ui_texts['buttons']['back'])

    with col3:  # This column will contain the "Next" button
        next_button = st.button(ui_texts['buttons']['next'])

    # Handling button functionality
    if back_button:
        st.session_state.page -= 1
        save_survey()
        st.rerun()

    if next_button:
        # save free text key before validation
        free_key = f"reason_free_text_{text_id}"
        if free_key in st.session_state:
            st.session_state["survey"]["responses"][text_id]["reason_free_text"] = \
                st.session_state[free_key]

        # Ensure validation_keys is a list
        if validation_keys and isinstance(validation_keys, str):
            validation_keys = [validation_keys]

        # Perform validation if validation_keys are provided
        if (validation_keys and (st.session_state.page != 9 and st.session_state.page != 12)):
            # Check if any mandatory question is unanswered
            if any(st.session_state["survey"]["responses"].get(key) in [None, ""] for key in validation_keys):
                # Set validation error flag in session state
                st.session_state["validation_error"] = True
                return  # Stop execution to prevent page navigation
            else:
                # Clear validation error if validation passes
                st.session_state["validation_error"] = False

        if (validation_keys and (st.session_state.page == 9 or st.session_state.page == 12)):
            # Check if any mandatory question is unanswered
            if any(st.session_state["survey"]["responses"][text_id].get(key) in [None, ""] for key in validation_keys):
                # Set validation error flag in session state
                st.session_state["validation_error"] = True
                return  # Stop execution to prevent page navigation
            else:
                # Clear validation error if validation passes
                st.session_state["validation_error"] = False

        if st.session_state.page == 13:
            st.session_state.page += 1
            save_survey()
            st.rerun()
        elif post_complete and int(st.session_state.post_counter) == 1:
            st.session_state.page = 13
            save_survey()
            st.rerun()
        elif post_complete and int(st.session_state.post_counter) != 1:
            # This is where we loop!
            st.session_state.page = 12
            st.session_state["post_counter"] -= 1
            save_survey()
            st.rerun()
        else:
            st.session_state.page += 1
            save_survey()
            st.rerun()

def page_dummy(next_page):
    instance = st.session_state["survey"]["instance"][0]
    # st.markdown("<div style='height: 1px;'></div>", unsafe_allow_html=True)  # Spacer
    st.title("")
    st.markdown("")
    st.markdown("")
    st.markdown("")
    st.markdown("")
    st.markdown("")
    st.markdown("")
    # Simulate a delay before navigating to the next page
    # if you set this too low, the time will not be enough for streamlit to fully execute, so
    # it will look like the page is not working
    time.sleep(0.2)  # Wait for X seconds (adjust as needed)
    st.session_state.page = next_page  # Move to the next page
    st.rerun()


# _________________ EXECUTION STARTS HERE _____________________________
# Initialize session states if not set
if 'page' not in st.session_state:
    st.session_state.page = 1
if 'survey' not in st.session_state:
    st.session_state.survey = {"responses":{}, "posts":[]}
if 'posts' not in st.session_state:
    st.session_state.posts = []
if 'prolific_id' not in st.session_state:
    st.session_state.prolific_id = None
# Load and store data in session_state if not already done
if "post_text" not in st.session_state:
    st.session_state.post_text = ""
if "image_path" not in st.session_state:
    st.session_state.image_path = ""
if "post_counter" not in st.session_state:
    st.session_state.post_counter = 5

#Set number of posts to be annotated per survey
survey_sample_size = 5

# Page 1: Consent Form
if st.session_state.page == 1:
    st.title(study_data["welcome"])
    st.subheader(study_data["welcome_subheader"])
    st.markdown(study_data["intro_text"])
    st.divider()
    st.markdown(study_data["warning_text"])
    st.divider()

    col1, col2 = st.columns([.5, 18])  # Adjust column ratios as needed

    with col1:
        agreed = st.checkbox("  ")

    with col2:
        st.markdown(study_data["consent_text"])

    # Proceed to next page if consent is given and Prolific ID is entered
    if agreed:
        st.session_state['survey']['start_time'] = str(datetime.now())

        st.session_state.prolific_id = st.text_input(label=ui_texts['instructions']['prolific'])

        st.session_state['survey']['agreed'] = agreed
        st.session_state['survey']['prolific_id'] = st.session_state.prolific_id
        if st.button(ui_texts['buttons']['next']):
            if not st.session_state.prolific_id:
                st.error(ui_texts['errors']['prolific_mandatory'])
            else:
                st.session_state.page += 1
                st.rerun()

# Page 2: Load survey and sample data
elif st.session_state.page == 2:

    st.title("Loading Survey")

    # Check for previous incomplete surveys
    load_study_file(st.session_state.prolific_id)


# Page 3: Preliminary Questions
elif st.session_state.page == 3:
    # REMOVE THIS LATER!
    st.session_state.page = 7
    st.rerun()

    st.title("Preliminary Questions")
    st.markdown(ui_texts["instructions"]["current_emotion_state"])
    if st.button(ui_texts['buttons']['next']):
            st.session_state.page += 1
            st.rerun()

#Page 4: Current Emotion State
elif st.session_state.page == 4:

    st.title("About your emotional state")
    st.markdown(f"""First, we want to know more about you. Please tell us about your current emotional state.""")

    # Define the key for this question in session state
    emotion_key = "part_curr_emo_state"

    # Initialize the session state for this question if it doesn't exist
    if emotion_key not in st.session_state["survey"]["responses"]:
        st.session_state["survey"]["responses"][emotion_key] = None

    # Render the radio button and set the default value based on session state
    st.session_state["survey"]["responses"][emotion_key] = st.radio(
        "Which emotion do you feel most strongly right now?",
        options=[
            "Anger", "Boredom", "Disgust", "Fear", "Guilt", "Joy", "Pride", "Relief", 
            "Sadness", "Shame", "Surprise", "Trust", "I currently do not feel any emotion"
        ],
        index=(
            list([
                "Anger", "Boredom", "Disgust", "Fear", "Guilt", "Joy", "Pride", "Relief", 
                "Sadness", "Shame", "Surprise", "Trust", "I currently do not feel any emotion"
            ]).index(st.session_state["survey"]["responses"][emotion_key])
            if st.session_state["survey"]["responses"][emotion_key] else None
        )
    )
    # Display a warning if validation fails
    if st.session_state.get("validation_error", False):
        st.warning("Please make sure to answer all questions before proceeding.")

    next_back_buttons(validation_keys=emotion_key)

# Preliminary Questions Personality
elif st.session_state.page == 5:
    st.title("About your personality")
    st.markdown(f"""Now we would like to know more about your personality.
    Please answer the following questions about your personality traits. 
    Please answer truthfully; your answers will not affect your ability to participate in the study.""", unsafe_allow_html=True)
    if st.button(ui_texts['buttons']['next']):
            st.session_state.page += 1
            st.rerun()
        
# Personality test goes here!
elif st.session_state.page == 6:
    st.title("About your personality")
    st.markdown(f"""
    Please select a value below each statement to indicate the extent to which you agree 
    or disagree with that statement. You should rate the extent to which the pair of traits applies 
    to you, even if one characteristic applies more strongly than the other.""", unsafe_allow_html=True)

    # Display the scale explanation
    st.markdown(
        """
        <div style="display: flex; justify-content: space-between; text-align: center;">
            <span>1 = Disagree<br>strongly</span>
            <span>2 = Disagree<br>moderately</span>
            <span>3 = Disagree<br>a little</span>
            <span>4 = Neither agree<br>nor disagree</span>
            <span>5 = Agree<br>a little</span>
            <span>6 = Agree<br>moderately</span>
            <span>7 = Agree<br>strongly</span>
        </div>
        """,
        unsafe_allow_html=True
    )

    # List of personality trait questions
    personality_traits_questions = [
        "I see myself as extraverted, enthusiastic.",
        "I see myself as critical, quarrelsome.",
        "I see myself as dependable, self-disciplined.",
        "I see myself as anxious, easily upset.",
        "I see myself as open to new experiences, complex.",
        "I see myself as reserved, quiet.",
        "I see myself as sympathetic, warm.",
        "I see myself as disorganized, careless.",
        "I see myself as calm, emotionally stable.",
        "I see myself as conventional, uncreative."
    ]

    # List to store the keys for validation
    validation_keys = []

    # Iterate over the personality questions
    for i, trait in enumerate(personality_traits_questions, start=1):
        # Define a unique key for each question
        trait_key = f"personality_participant_{i}"

        # Add the key to the validation list
        validation_keys.append(trait_key)

        # Initialize the session state for this question if it doesn't exist
        if trait_key not in st.session_state["survey"]["responses"]:
            st.session_state["survey"]["responses"][trait_key] = None

        # Render the radio buttons for each question
        st.session_state["survey"]["responses"][trait_key] = st.radio(
            label=trait,
            options=list(range(1, 8)),  # Options from 1 to 7
            index=(
                st.session_state["survey"]["responses"][trait_key] - 1
                if st.session_state["survey"]["responses"][trait_key] else None
            ),
            horizontal=True  # Display options horizontally
        )

    # Display the scale explanation again at the bottom
    st.markdown(
        """
        <div style="display: flex; justify-content: space-between; text-align: center;">
            <span>1 = Disagree<br>strongly</span>
            <span>2 = Disagree<br>moderately</span>
            <span>3 = Disagree<br>a little</span>
            <span>4 = Neither agree<br>nor disagree</span>
            <span>5 = Agree<br>a little</span>
            <span>6 = Agree<br>moderately</span>
            <span>7 = Agree<br>strongly</span>
        </div>
        """,
        unsafe_allow_html=True
    )

    # Display a warning if validation fails
    if st.session_state.get("validation_error", False):
        st.warning("Please make sure to answer all questions before proceeding.")

    next_back_buttons(validation_keys=validation_keys)    

# Intro to the actual anntation task
elif st.session_state.page == 7 and int(st.session_state.post_counter) == 5:
    st.title("Introduction to the task")
    st.markdown(f"""You will now receive an introductory task to familiarize yourself with emotion annotation.
                 To do so, you will fist see a text
                    describing an event that occurred in the life of the text's author. Don’t be surprised if
                    the text is not perfectly grammatical, or if you find that some words are missing.
                    You will then be asked to assess what emotion was experienced by the author. """, unsafe_allow_html=True)
    if st.button(ui_texts['buttons']['next']):
            st.session_state.page += 1
            st.rerun()

# Intro into annotation if its not the first post any more
elif st.session_state.page == 7 and int(st.session_state.post_counter) != 5:
    st.title("Introduction to the next text")
    st.markdown(f"""Now, you will see a new text. 
                """, unsafe_allow_html=True)
    next_back_buttons()


# Begin new Post
elif st.session_state.page == 8:
    st.session_state.page = 9
    st.rerun()

    #st.title(f"Text {6 - st.session_state.post_counter}/{survey_sample_size}")

    #counter = int(st.session_state.post_counter) - 1 

    #gender = st.session_state.posts[counter]['gender']
    #education = st.session_state.posts[counter]['education']

    #if education == "High school":
    #    education = "High school diploma"

    # st.markdown(f"""     This is a description of the author
    # <div class="argument-box">
    # {f"A {st.session_state.posts[counter]['age']}-year-old {gender.lower()} person who has a {education} and identifies as {st.session_state.posts[counter]['ethnicity']} in terms of ethnicity."}
    # </div>
    # This is the event that occurred in the life of the author:
    # <div class="argument-box">{st.session_state.posts[counter]['hidden_emo_text']}
    # </div>
    # """, unsafe_allow_html=True)

    next_back_buttons()


# Annotate Emotions
elif st.session_state.page == 9:
    counter = int(st.session_state.post_counter) - 1 
    text_id = st.session_state.posts[counter]['text_id']
    #text_id = str(text_id) + "_" + st.session_state.posts[counter]['label_type']

    st.session_state["survey"]["responses"][text_id] = {}

    st.title("Emotion Annotation")
    #gender = st.session_state.posts[counter]['gender']
    #education = st.session_state.posts[counter]['education']

    #if education == "High school":
    #    education = "High school diploma"

    st.markdown(f"""     
    This page introduces you to the task of emotion annotation. The following text describes an event that occurred in the life of the author of the text:
    <div class="argument-box">{"When an ex boyfriend pleaded for me to take him back"}
    </div>
    """, unsafe_allow_html=True)

    # Define the key for this question in session state
    emotion_key = "emotion"

    # Initialize the session state for this question if it doesn't exist
    if emotion_key not in st.session_state["survey"]["responses"][text_id]:
        st.session_state["survey"]["responses"][text_id][emotion_key] = None

    # Render the radio button and set the default value based on session state
    st.session_state["survey"]["responses"][text_id][emotion_key] = st.radio(
        "What do you think the author of the text felt when experiencing this event?",
        options=[
            "Anger", "Boredom", "Disgust", "Fear", "Guilt", "Joy", "Pride", "Relief", 
            "Sadness", "Shame", "Surprise", "Trust"
        ],
        index=(
            list([
                "Anger", "Boredom", "Disgust", "Fear", "Guilt", "Joy", "Pride", "Relief", 
                "Sadness", "Shame", "Surprise", "Trust"
            ]).index(st.session_state["survey"]["responses"][text_id][emotion_key])
            if st.session_state["survey"]["responses"][text_id][emotion_key] else None
        )
    )

    confidence_key = "confidence"

    # Initialize the session state for this question if it doesn't exist
    if confidence_key not in st.session_state["survey"]["responses"][text_id]:
        st.session_state["survey"]["responses"][text_id][confidence_key] = None

    # Render the radio buttons for each question
    st.session_state["survey"]["responses"][text_id][confidence_key] = st.radio(
        label="How confident are you about your answer? 1 means not confident at all and 5 means very confident.",
        options=list(range(1, 6)),  # Options from 1 to 5
        index=(
            st.session_state["survey"]["responses"][text_id][confidence_key] - 1
            if st.session_state["survey"]["responses"][text_id][confidence_key] else None
        ),
        horizontal=True  # Display options horizontally
    )


    # Display the scale explanation
    st.markdown(
        """
        <div style="display: flex; justify-content: space-between; text-align: center;">
            <span>1 = not at all confident,</span>
            <span>2 = a little confident,</span>
            <span>3 = moderately confident,</span>
            <span>4 = mostly confident,</span>
            <span>5 = very confident</span>
        </div>
        """,
        unsafe_allow_html=True
    )
    

    # Display a warning if validation fails
    if st.session_state.get("validation_error", False):
        st.warning("Please make sure to answer all required questions before proceeding.")

    next_back_buttons(validation_keys=[emotion_key, confidence_key], text_id = text_id)

#Dummy page to solve scrolling problem:
elif st.session_state.page == 10:
    st.title("")
    st.markdown("")
    st.markdown("")
    st.markdown("")
    st.markdown("")
    st.markdown("")
    st.markdown("")
    # Simulate a delay before navigating to the next page
    # if you set this too low, the time will not be enough for streamlit to fully execute, so
    # it will look like the page is not working
    time.sleep(0.1)  # Wait for X seconds (adjust as needed)
    st.session_state.page +=1 # Move to the next page
    st.rerun() 

elif st.session_state.page == 11:
    st.title("Introduction to emotion perspective taking")
    st.markdown(f"""Now that you are familiar with the task of emotion annotation we can move on to emotion perspective taking.
                 You will first see a text
                    describing an event that occurred in the life of the text's author. Don’t be surprised if
                    the text is not perfectly grammatical, or if you find that some words are missing.
                    You will then see two possible emotional interpretations of the text given to us by two different annotators. You will be asked to assess why an annotator might have chosen one emotion label over the other. """, unsafe_allow_html=True)
    if st.button(ui_texts['buttons']['next']):
        st.session_state.page += 1
        st.rerun()

elif st.session_state.page == 12:
    counter = int(st.session_state.post_counter) - 1 
    text_id = st.session_state.posts[counter]['text_id']

    st.title("Emotion Perspective Taking")

    original_emotion = st.session_state.posts[counter]['original_emotion']
    candidate_emotions = st.session_state.posts[counter]['candidate_emotions'].replace('[','').replace(']','').replace("'", "").split(",")

    if candidate_emotions[0] == original_emotion:
        display_emotion = candidate_emotions[1]
    else:
        display_emotion = candidate_emotions[0]

    st.markdown("""
    <style>
    .intro-box {
        background-color: #f5f7fa;
        border-left: 6px solid #004d40;
        padding: 18px;
        border-radius: 8px;
        margin-bottom: 25px;
    }

    .backlit-green {
        background-color: #004d40;
        color: white;
        padding: 2px 6px;
        border-radius: 4px;
        font-family: 'Courier New', Courier, monospace; 
        font-size: 16px; 
    }
    </style>
    """, unsafe_allow_html=True)

    st.markdown(f"""You will now see a different event:""", unsafe_allow_html=True)

    st.markdown(f"""
    <div class="intro-box">
    <div class="argument-box">
    {st.session_state.posts[counter]['hidden_emo_text']}
    </div>
    <br>
    We have shown this text to two annotators who gave us different labels. Why would a person annotating this text choose <span class="backlit-green">{display_emotion}</span> rather than <span class="backlit-green">{original_emotion}</span>?
    </div>
    """, unsafe_allow_html=True)
    
    # st.title("Emotion Perspective Taking")
    # original_emotion = st.session_state.posts[counter]['original_emotion']
    # candidate_emotions = st.session_state.posts[counter]['candidate_emotions'].replace('[','').replace(']','').replace("'", "").split(",")
    # if candidate_emotions[0] == original_emotion:
    #     display_emotion = candidate_emotions[1]
    # else:
    #     display_emotion = candidate_emotions[0]
    
    #  # Define the key for this question in session state

    # st.markdown("""
    #     <style>
    #     .backlit-green {
    #         background-color: #004d40;
    #         color: white;
    #         padding: 2px 6px;
    #         border-radius: 4px;
    #         font-family: 'Courier New', Courier, monospace; 
    #         font-size: 16px; 
    #     }
    #     </style>
    #     """, unsafe_allow_html=True)

    # st.markdown(f"""     
    # You will now see a different event, alongside two emotions that were assigned by previous annotators:
    # <div class="argument-box">{st.session_state.posts[counter]['hidden_emo_text']}
    # </div>
    # Why would a person annotating this text choose 
    # <span class="backlit-green">{display_emotion}</span> 
    # rather than 
    # <span class="backlit-green">{original_emotion}</span>?
    # """, unsafe_allow_html=True)

    #st.session_state.survey['feedback'] = st.text_area("Answer: ", key=f"feedback")

    #confidence_key = "equally_valid"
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
    key_free_text = "reason_free_text"
    key_ambiguity = 'ambiguity'

    keys_list = [key_1, key_2, key_3, key_4, key_5, key_6, key_7, key_8, key_9, key_10, key_free_text, key_ambiguity]

    # initialize response if it doesn't exist
    if text_id not in st.session_state["survey"]["responses"]:
        st.session_state["survey"]["responses"][text_id] = {}

    # Initialize the session state for this question if it doesn't exist
    for key in keys_list:
        if key not in st.session_state["survey"]["responses"][text_id]:
            st.session_state["survey"]["responses"][text_id][key] = None

    #st.markdown(f"""**Reasons based on the text:**""", unsafe_allow_html=True)

    # --- Shared radio config ---
    options = [True, False]
    labels = {True: "Yes", False: "No"}

    # --- Render radios ---
    safe_radio("The event itself could evoke either of the emotions.", key_4)

    safe_radio("Both emotions happen at the same time.", key_10)

    #safe_radio("Both emotions are described, but they occur in different parts of the text.",key_1)
    safe_radio("The emotional tone shifts within the text, and each annotator focused on a different segment.",key_1)

    #safe_radio("The overall topic of the text aligns with one emotion, but the concrete event aligns with the other emotion.", key_2)
    safe_radio("The feeling of the overall topic of the text differs from the feeling of the specific described event.", key_2)

    safe_radio('Both assigned emotions are very similar to each other.', key_5)

    safe_radio('The correct label is missing from the available options, so the annotator had to choose the "least wrong" option.', key_6)

    safe_radio('One of the labels is wrong.', key_7)

    #safe_radio('The annotators had different lived experiences and disagreed because of that.', key_8)
    safe_radio('The disagreement may reflect differences in personal experience with similar situations between annotators.', key_8)

    #safe_radio('The annotators had different personalities and disagreed because of that.', key_9)
    safe_radio('The disagreement may reflect differences in personality between annotators.', key_9)

    safe_radio("The text misses information that would clarify which emotion is correct.",key_3)

    # Render the radio buttons for each question
    st.session_state["survey"]["responses"][text_id][key_ambiguity] = st.radio(
        label="How ambiguous is the text? 1 means not ambiguous at all and 5 means very ambiguous.",
        options=list(range(1, 6)),  # Options from 1 to 5
        index=(
            st.session_state["survey"]["responses"][text_id][key_ambiguity] - 1
            if st.session_state["survey"]["responses"][text_id][key_ambiguity] else None
        ),
        horizontal=True  # Display options horizontally
    )

    st.markdown("**Explain the reason for the disagreement between the two labels here**")

    st.text_area(
    "Your answer:",
    key=f"{key_free_text}_{text_id}",
    )

    # store it AFTER rendering
    #st.session_state["survey"]["responses"][text_id][key_free_text] = st.session_state[f"{text_id}_{key_free_text}"]

    validation_keys = [key_1, key_2, key_3, key_4, key_5, key_6, key_7, key_8, key_9, key_10]
    # Pass the validation keys to the next_back_buttons function
    next_back_buttons(post_complete=True,validation_keys=validation_keys, text_id=text_id)

# Annotate Annotator Demographics
elif st.session_state.page == 13:

    st.title("Almost done!")
    st.markdown(f"""
    We now ask you to provide some demographic information about <b>yourself</b>. These variables will be used in the study
    to investigate relationships between demographics, emotions and your perception of the author of a text. We take your privacy very seriously.
    All data you provide will be fully anonymized.
    """, unsafe_allow_html=True)

    # Define keys for the questions
    age_key = "participant_age"
    gender_key = "participant_gender"
    gender_specify_key = "participant_gender_specified"
    education_key = "participant_education"
    profession_key = "participant_profession"
    ethnicity_key = "participant_ethnicity"
    additional_speaker_information = "participant_additional_information"

    # Initialize session state for the questions if they don't exist
    if age_key not in st.session_state["survey"]["responses"]:
        st.session_state["survey"]["responses"][age_key] = ""
    if gender_key not in st.session_state["survey"]["responses"]:
        st.session_state["survey"]["responses"][gender_key] = None
    if gender_specify_key not in st.session_state["survey"]["responses"]:
        st.session_state["survey"]["responses"][gender_specify_key] = ""
    if education_key not in st.session_state["survey"]["responses"]:
        st.session_state["survey"]["responses"][education_key] = None
    if ethnicity_key not in st.session_state["survey"]["responses"]:
        st.session_state["survey"]["responses"][ethnicity_key] = ""
    if additional_speaker_information not in st.session_state["survey"]["responses"]:
        st.session_state["survey"]["responses"][additional_speaker_information] = ""

    # Render the first question: Age
    st.session_state["survey"]["responses"][age_key] = st.text_input(
        "How old are you?",
        value=st.session_state["survey"]["responses"][age_key]
    )

    # Render the second question: Gender
    st.session_state["survey"]["responses"][gender_key] = st.radio(
        "With which gender do you identify?",
        options=["Woman", "Man", "Gender Variant / Non-Conforming / Non-binary", "Specify your own"],
        index=(
            ["Woman", "Man", "Gender Variant / Non-Conforming / Non-binary", "Specify your own"].index(
                st.session_state["survey"]["responses"][gender_key]
            )
            if st.session_state["survey"]["responses"][gender_key] else None
        )
    )

    # If gender is "Specify your own," show a text area for specification
    if st.session_state["survey"]["responses"][gender_key] == "Specify your own":
        st.session_state["survey"]["responses"][gender_specify_key] = st.text_area(
            "",
            value=st.session_state["survey"]["responses"][gender_specify_key]
        )

    # Render the third question: Education
    st.session_state["survey"]["responses"][education_key] = st.radio(
        "What is the highest level of education you completed?",
        options=["No formal qualification", "Secondary Eductation", "High School", "Undegraduate degree (BA/BSc/other)", "Graduate degree (MA/MSc/MPhil/other)", "Doctorate degree (PhD/other)"],
        index=(
            ["No formal qualification", "Secondary Eductation", "High School", "Undegraduate degree (BA/BSc/other)", "Graduate degree (MA/MSc/MPhil/other)", "Doctorate degree (PhD/other)"].index(
                st.session_state["survey"]["responses"][education_key]
            )
            if st.session_state["survey"]["responses"][education_key] else None
        )
    )

    # # Render the question: Ethnicity
    # st.session_state["survey"]["responses"][ethnicity_key] = st.radio(
    #     "With which of the following ethnic groups do you identify the most?",
    #     options=["Australian/New Zealander", "North Asian", "South Asian", "East Asian", "Middle Eastern", "European", "African", "North American", "South American", "Hispanic/Latino", "Indigenous", "Prefer not to answer", "Other"],
    #     index=(
    #         ["Australian/New Zealander", "North Asian", "South Asian", "East Asian", "Middle Eastern", "European", "African", "North American", "South American", "Hispanic/Latino", "Indigenous", "Prefer not to answer", "Other"].index(
    #             st.session_state["survey"]["responses"][ethnicity_key]
    #         )
    #         if st.session_state["survey"]["responses"][ethnicity_key] else None
    #     )
    # )

    # Display a warning if validation fails
    if st.session_state.get("validation_error", False):
        st.warning("Please make sure to answer all required questions before proceeding.")

    next_back_buttons(validation_keys=[age_key, gender_key, education_key])

elif st.session_state.page == 14:
    st.title("Feedback")
    st.markdown(f"{ui_texts['messages']['feedback']}", unsafe_allow_html=True)
    st.session_state.survey['feedback'] = st.text_area("Comments: ", key=f"feedback")
    if st.button(ui_texts['buttons']['finish']):
        st.session_state.page = "end2"
        st.session_state['survey']['end_time'] = str(datetime.now())
        st.rerun()

# Final Page: Thank You Message
elif st.session_state.page == "end2":
    st.write(ui_texts['messages']['thank_you_end'].replace("{completion_url}",
                                                           'https://app.prolific.com/submissions/complete?cc=C7VK1WG5'))
    # st.write(st.session_state.survey)
    st.session_state["survey"]["complete"] = True
    save_survey()
    st.stop()
