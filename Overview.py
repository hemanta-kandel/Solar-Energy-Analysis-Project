import os
import json
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split

from data_loader import (
    load_plant1_dataframe,
    load_plant1_weather_dataframe,
    load_plant2_dataframe,
    load_plant2_weather_dataframe,
    BASE_DIR,
)

# Load cached datasets
try:
    plant1_dataframe = load_plant1_dataframe()
    plant1_weather_dataframe = load_plant1_weather_dataframe()
    plant2_dataframe = load_plant2_dataframe()
    plant2_weather_dataframe = load_plant2_weather_dataframe()
except Exception as e:
    st.sidebar.warning(f"Data loading issue: {e}")
    plant1_dataframe = pd.DataFrame()
    plant1_weather_dataframe = pd.DataFrame()
    plant2_dataframe = pd.DataFrame()
    plant2_weather_dataframe = pd.DataFrame()

st.sidebar.title('Navigator')

def for_some_reason_sidebar():
    st.title('Kaggle Dataset (Solar-power-generation-data)')

def BasicTask():
    st.subheader('Project Overview')
    st.write('If you are interested in Data science and machine learning but lack of presenting it. This course is absolutely great to watch. This include the library named Streamlit for a interactive dashboard with pure python code no html, css or js needed.')
    st.write('This may lack the real beauty, and animation that can be only achieve with css and js. For just template it is good.')

for_some_reason_sidebar()
BasicTask()

DATA_FILE = os.path.join(BASE_DIR, "reviews.json")

def load_reviews():
    if os.path.exists(DATA_FILE) and os.path.getsize(DATA_FILE) > 0:
        try:
            with open(DATA_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
                return data if isinstance(data, list) else []
        except (json.JSONDecodeError, TypeError, OSError):
            return []
    return []

def save_review(name, rating, comment):
    reviews = load_reviews()
    new_review = {"name": name, "rating": rating, "comment": comment}
    reviews.append(new_review)
    try:
        with open(DATA_FILE, "w", encoding="utf-8") as f:
            json.dump(reviews, f, indent=4)
    except OSError as e:
        st.error(f"Could not persist review: {e}")

st.title("Share Your Website Visiting  Experiences : Reviews")

if "review_submitted" not in st.session_state:
    st.session_state.review_submitted = False

def render_review_form():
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
            st.rerun()
        else:
            st.error("Please fill out all fields.")

render_review_form()

st.divider()
st.subheader("All-Time Reviews")

all_reviews = load_reviews()

if not all_reviews or not isinstance(all_reviews, list):
    st.info("No reviews yet.")
else:
    for review in all_reviews[::-1]:
        name = review.get('name', 'Anonymous')
        rating = review.get('rating', 'N/A')
        comment = review.get('comment', '')
        
        st.markdown(f"### 👤 {name}")
        st.markdown(f"⭐ **Rating:** {rating}/5")
        st.write(comment)
        st.divider()
