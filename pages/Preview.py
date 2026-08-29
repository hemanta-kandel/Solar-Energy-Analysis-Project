import os
import sys

current_dir = os.path.dirname(os.path.abspath(__file__))
root_path = os.path.dirname(current_dir)

if root_path not in sys.path:
    sys.path.append(root_path)

import numpy as np 
import pandas as pd 
import matplotlib.pyplot as plt 
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error
import streamlit as st

from data_loader import (
    load_plant1_dataframe,
    load_plant1_weather_dataframe,
    load_plant2_dataframe,
    load_plant2_weather_dataframe,
    get_aligned_training_data,
)

st.title('Project Result')

plant1_dataframe = load_plant1_dataframe()
plant1_weather_dataframe = load_plant1_weather_dataframe()
plant2_dataframe = load_plant2_dataframe()
plant2_weather_dataframe = load_plant2_weather_dataframe()

def pandas_work():
    st.header('Data set overview')
    st.subheader('Plant 1 Data')
    st.dataframe(plant1_dataframe)
    st.subheader('Plant 1 weather data')
    st.dataframe(plant1_weather_dataframe)
    st.subheader('Plant 2 Data')
    st.dataframe(plant2_dataframe)
    st.subheader('Plant 2 Weather data')
    st.dataframe(plant2_weather_dataframe)

def numpy_work():
    st.header('Dataset Data')
    st.subheader('  - Mean of data')

    st.write(list(plant1_dataframe.columns))
    # Mean
    mean_plant1_yield = np.mean(plant1_dataframe['TOTAL_YIELD'])
    mean_plant2_yield = np.mean(plant2_dataframe['TOTAL_YIELD'])

    mean_plant1_weather_ambient = np.mean(plant1_weather_dataframe['AMBIENT_TEMPERATURE'])
    mean_plant1_weather_module = np.mean(plant1_weather_dataframe['MODULE_TEMPERATURE'])
    mean_plant1_weather_irradiation = np.mean(plant1_weather_dataframe['IRRADIATION'])

    mean_plant2_weather_ambient = np.mean(plant2_weather_dataframe['AMBIENT_TEMPERATURE'])
    mean_plant2_weather_module = np.mean(plant2_weather_dataframe['MODULE_TEMPERATURE'])
    mean_plant2_weather_irradiation = np.mean(plant2_weather_dataframe['IRRADIATION'])

    st.write("Plant 1 mean data :------------------ ")
    st.write("Plant 1 Yield mean : ", mean_plant1_yield)
    st.write("Plant 1 Ambient mean Temperature : ", mean_plant1_weather_ambient)
    st.write("Plant 1 Module mean Temperature :  ", mean_plant1_weather_module)
    st.write("Plant 1 Irradiation mean per unit : ", mean_plant1_weather_irradiation)

    st.write("Plant 2 Mean Data :------------------ ")
    st.write("Plant 2 Yield mean : ", mean_plant2_yield)
    st.write("Plant 2 Ambient mean Temperature : ", mean_plant2_weather_ambient)
    st.write("Plant 2 Module mean Temperature : ", mean_plant2_weather_module)
    st.write("Plant 2 Irradiation mean per unit : ", mean_plant2_weather_irradiation)

def Plottingwork():
    st.header("Plotting Data")

    # Plant 1 Chart
    fig1, axs1 = plt.subplots(figsize=(10, 4))
    xforplot1 = plant1_weather_dataframe["AMBIENT_TEMPERATURE"]
    axs1.plot(xforplot1, color="orange")
    axs1.set_title("Plant 1 Ambient Temperature")
    axs1.set_xlabel("Observation Index")
    axs1.set_ylabel("Ambient Temp (°C)")
    st.pyplot(fig1)
    plt.close(fig1)

    # Plant 2 Chart
    fig2, axs2 = plt.subplots(figsize=(10, 4))
    xforplot2 = plant2_weather_dataframe["AMBIENT_TEMPERATURE"]
    axs2.plot(xforplot2, color="blue")
    axs2.set_title("Plant 2 Ambient Temperature")
    axs2.set_xlabel("Observation Index")
    axs2.set_ylabel("Ambient Temp (°C)")
    st.pyplot(fig2)
    plt.close(fig2)

@st.cache_resource(show_spinner="Training Machine Learning Model...")
def train_rf_model():
    master_df = get_aligned_training_data()
    xvalue = master_df[["P1_YIELD", "P2_YIELD"]].values
    yvalue = master_df[["P1_MOD_TEMP", "P2_MOD_TEMP"]].values

    xtrain, xtest, ytrain, ytest = train_test_split(
        xvalue, yvalue, test_size=0.2, random_state=42
    )

    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(xtrain, ytrain)

    predict_model = model.predict(xtest)
    model_r2 = float(r2_score(ytest, predict_model))
    mae = float(mean_absolute_error(ytest, predict_model))

    return xvalue.shape[0], predict_model[:5], model_r2, mae

def Training():
    st.header("Machine Learning Model Training")

    total_rows, sample_preds, model_r2, mae = train_rf_model()

    st.write(
        f"Master dataset successfully aligned! Total shared rows: **{total_rows}**"
    )

    st.subheader("Model Training Output")
    st.write("Sample Predictions (Plant 1 & 2 Module Temp):", sample_preds)
    st.write(f"The model R² Score: **{model_r2:.4f}**")
    st.write(f"Average Prediction Error (MAE): **{mae:.2f}°C**")

pandas_work()
numpy_work()
Plottingwork()
Training()
