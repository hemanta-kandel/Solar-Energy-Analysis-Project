import pandas as pd 
import numpy as np 
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
import streamlit as st
import os 
import json

# Try loading datasets gracefully in case files are missing locally
try:
    # Force the 'python' engine to avoid Python 3.14 C-parser conflicts
    plant1_dataframe = pd.read_csv('Plant_1_Generation_Data.csv', engine='python')
    plant1_weather_dataframe = pd.read_csv('Plant_1_Weather_Sensor_Data.csv', engine='python')
    plant2_dataframe = pd.read_csv('Plant_2_Generation_Data.csv', engine='python')
    plant2_weather_dataframe = pd.read_csv('Plant_2_Weather_Sensor_Data.csv', engine='python')
    
except FileNotFoundError as e:
    st.sidebar.warning(f"Data file missing: {e.filename}")

st.sidebar.title('Navigator')

def for_some_reason_sidebar():
    st.title('Kaggle Dataset (Solar-power-generation-data)')

def BasicTask():
    st.subheader('Project Overview')
    st.write('If you are interested in Data science and machine learning but lack of presenting it. This course is absolutely great to watch. This include the library named Streamlit for a interactive dashboard with pure python code no html, css or js needed.')
    st.write('This may lack the real beauty, and animation that can be only achieve with css and js. For just template it is good.')

for_some_reason_sidebar()
BasicTask()

DATA_FILE = "reviews.json"

def load_reviews():
    if os.path.exists(DATA_FILE) and os.path.getsize(DATA_FILE) > 0:
        try:
            with open(DATA_FILE, "r") as f:
                data = json.load(f)
                # Force checking that data is explicitly a list to prevent Index/Key errors
                return data if isinstance(data, list) else []
        except (json.JSONDecodeError, TypeError):
            return []
    return []

def save_review(name, rating, comment):
    reviews = load_reviews()
    new_review = {"name": name, "rating": rating, "comment": comment}
    reviews.append(new_review)
    with open(DATA_FILE, "w") as f:
        json.dump(reviews, f, indent=4)
        
st.title("Share Your Website Visiting  Experiences : Reviews")

# Using Streamlit session state to manage dynamic review rendering safely across fragments
if "review_submitted" not in st.session_state:
    st.session_state.review_submitted = False

@st.fragment
def review_form_fragment():
    with st.form(key="review_form", clear_on_submit=True):
        st.subheader("Leave a Review")
        user_name = st.text_input("Your Name")
        rating = st.slider("Rating", min_value=1, max_value=5, value=5)
        comment = st.text_area("Your Review")
        submit_button = st.form_submit_button(label="Submit Review")

    if submit_button:
        if user_name.strip() and comment.strip():
            save_review(user_name, rating, comment)
            st.toast("Review saved successfully!")
            st.session_state.review_submitted = True
            # Safely triggers a rerun of the entire app context, updating the historical list below
            st.meta_rerun() if hasattr(st, "meta_rerun") else st.rerun()
        else:
            st.error("Please fill out all fields.")

# Render the fast form component
review_form_fragment()

st.divider()
st.subheader("All-Time Reviews")

all_reviews = load_reviews()

# Bulletproof structural check before index traversal
if not all_reviews or not isinstance(all_reviews, list):
    st.info("No reviews yet.")
else:
    # Use reliable slice syntax [::-1] instead of reversed() to guarantee safe indexing output
    for review in all_reviews[::-1]:
        # Graceful fallback values preventing missing key errors inside the dictionary
        name = review.get('name', 'Anonymous')
        rating = review.get('rating', 'N/A')
        comment = review.get('comment', '')
        
        st.markdown(f"### 👤 {name}")
        st.markdown(f"⭐ **Rating:** {rating}/5")
        st.write(comment)
        st.divider()
