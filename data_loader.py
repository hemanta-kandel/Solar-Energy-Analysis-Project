import os
import pandas as pd
import streamlit as st

# Determine base directory reliably
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

@st.cache_data(show_spinner="Loading Plant 1 Generation Data...")
def load_plant1_dataframe() -> pd.DataFrame:
    """Load and parse Plant 1 Generation CSV data."""
    file_path = os.path.join(BASE_DIR, "Plant_1_Generation_Data.csv")
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Missing file: {file_path}")
    df = pd.read_csv(file_path, engine="python")
    if "DATE_TIME" in df.columns:
        df["DATE_TIME"] = pd.to_datetime(df["DATE_TIME"], dayfirst=True)
    return df

@st.cache_data(show_spinner="Loading Plant 1 Weather Data...")
def load_plant1_weather_dataframe() -> pd.DataFrame:
    """Load and parse Plant 1 Weather Sensor CSV data."""
    file_path = os.path.join(BASE_DIR, "Plant_1_Weather_Sensor_Data.csv")
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Missing file: {file_path}")
    df = pd.read_csv(file_path, engine="python")
    if "DATE_TIME" in df.columns:
        df["DATE_TIME"] = pd.to_datetime(df["DATE_TIME"])
    return df

@st.cache_data(show_spinner="Loading Plant 2 Generation Data...")
def load_plant2_dataframe() -> pd.DataFrame:
    """Load and parse Plant 2 Generation CSV data."""
    file_path = os.path.join(BASE_DIR, "Plant_2_Generation_Data.csv")
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Missing file: {file_path}")
    df = pd.read_csv(file_path, engine="python")
    if "DATE_TIME" in df.columns:
        df["DATE_TIME"] = pd.to_datetime(df["DATE_TIME"])
    return df

@st.cache_data(show_spinner="Loading Plant 2 Weather Data...")
def load_plant2_weather_dataframe() -> pd.DataFrame:
    """Load and parse Plant 2 Weather Sensor CSV data."""
    file_path = os.path.join(BASE_DIR, "Plant_2_Weather_Sensor_Data.csv")
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Missing file: {file_path}")
    df = pd.read_csv(file_path, engine="python")
    if "DATE_TIME" in df.columns:
        df["DATE_TIME"] = pd.to_datetime(df["DATE_TIME"])
    return df

@st.cache_data(show_spinner="Preparing model training dataset...")
def get_aligned_training_data():
    """
    Safely aggregate multi-inverter generation data by timestamp and merge with weather data.
    Prevents Cartesian product explosion (from 1.5M rows down to ~3,150 aligned rows).
    """
    p1_gen = load_plant1_dataframe()
    p1_weather = load_plant1_weather_dataframe()
    p2_gen = load_plant2_dataframe()
    p2_weather = load_plant2_weather_dataframe()

    # Aggregate inverter readings per timestamp
    p1_gen_agg = p1_gen.groupby("DATE_TIME")["TOTAL_YIELD"].mean().reset_index()
    p1_weather_agg = p1_weather.groupby("DATE_TIME")["MODULE_TEMPERATURE"].mean().reset_index()
    p1 = pd.merge(p1_gen_agg, p1_weather_agg, on="DATE_TIME", how="inner").rename(
        columns={"TOTAL_YIELD": "P1_YIELD", "MODULE_TEMPERATURE": "P1_MOD_TEMP"}
    )

    p2_gen_agg = p2_gen.groupby("DATE_TIME")["TOTAL_YIELD"].mean().reset_index()
    p2_weather_agg = p2_weather.groupby("DATE_TIME")["MODULE_TEMPERATURE"].mean().reset_index()
    p2 = pd.merge(p2_gen_agg, p2_weather_agg, on="DATE_TIME", how="inner").rename(
        columns={"TOTAL_YIELD": "P2_YIELD", "MODULE_TEMPERATURE": "P2_MOD_TEMP"}
    )

    master_df = pd.merge(p1, p2, on="DATE_TIME", how="inner")
    return master_df
