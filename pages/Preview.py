import os
import sys

current_dir = os.path.dirname(os.path.abspath(__file__))
root_path = os.path.dirname(current_dir)

if root_path not in sys.path:
    sys.path.append(root_path)

from Overview import (
    plant1_dataframe,
    plant1_weather_dataframe,
    plant2_dataframe,
    plant2_weather_dataframe,
)

import numpy as np 
import pandas as pd 
import matplotlib.pyplot as plt 
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error
import streamlit as st

st.title('Project Result')

combine = plant1_dataframe, plant1_weather_dataframe, plant2_dataframe, plant2_weather_dataframe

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

    data = [
        {
            'Plant': 'Plant 1',
            'Mean_Yield': mean_plant1_yield,
            'Mean_Ambient_Temp': mean_plant1_weather_ambient,
            'Mean_Module_Temp': mean_plant1_weather_module,
            'Mean_Irradiation': mean_plant1_weather_irradiation
        },
        {
            'Plant': 'Plant 2',
            'Mean_Yield': mean_plant2_yield,
            'Mean_Ambient_Temp': mean_plant2_weather_ambient,
            'Mean_Module_Temp': mean_plant2_weather_module,
            'Mean_Irradiation': mean_plant2_weather_irradiation
        }
     ]

    st.write("Plant 1 mean data :------------------ ")
    st.write("Plant 1 Yield mean : ",mean_plant1_yield)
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
    fig1, axs1 = plt.subplots()
    xforplot1 = plant1_weather_dataframe["AMBIENT_TEMPERATURE"]
    axs1.plot(xforplot1)
    axs1.set_title("Plant 1 Ambient Temperature")
    st.pyplot(fig1)

    # Plant 2 Chart
    fig2, axs2 = plt.subplots()
    xforplot2 = plant2_weather_dataframe["AMBIENT_TEMPERATURE"]
    axs2.plot(xforplot2)
    axs2.set_title("Plant 2 Ambient Temperature")
    st.pyplot(fig2)

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split


def Training():
    st.header("Machine Learning Model Training")

    # 1. Standardize timestamp columns to datetime objects across all dataframes
    for df in [
        plant1_dataframe,
        plant2_dataframe,
        plant1_weather_dataframe,
        plant2_weather_dataframe,
    ]:
        if "DATE_TIME" in df.columns:
            df["DATE_TIME"] = pd.to_datetime(df["DATE_TIME"])

    # 2. Merge Plant 1 Yield and Weather together
    p1 = pd.merge(
        plant1_dataframe[["DATE_TIME", "TOTAL_YIELD"]],
        plant1_weather_dataframe[["DATE_TIME", "MODULE_TEMPERATURE"]],
        on="DATE_TIME",
        how="inner",
    ).rename(
        columns={
            "TOTAL_YIELD": "P1_YIELD",
            "MODULE_TEMPERATURE": "P1_MOD_TEMP",
        }
    )

    # 3. Merge Plant 2 Yield and Weather together
    p2 = pd.merge(
        plant2_dataframe[["DATE_TIME", "TOTAL_YIELD"]],
        plant2_weather_dataframe[["DATE_TIME", "MODULE_TEMPERATURE"]],
        on="DATE_TIME",
        how="inner",
    ).rename(
        columns={
            "TOTAL_YIELD": "P2_YIELD",
            "MODULE_TEMPERATURE": "P2_MOD_TEMP",
        }
    )

    # 4. Master Merge: Align both plants together by their mutual timestamps
    # This completely eliminates row count mismatches across all files
    master_df = pd.merge(p1, p2, on="DATE_TIME", how="inner")

    # 5. Extract features (X) and targets (Y) safely from the single master dataset
    xvalue = master_df[["P1_YIELD", "P2_YIELD"]].values
    yvalue = master_df[["P1_MOD_TEMP", "P2_MOD_TEMP"]].values

    st.write(
        f"Master dataset successfully aligned! Total shared rows: **{xvalue.shape[0]}**"
    )

    # 6. Split data
    xtrain, xtest, ytrain, ytest = train_test_split(
        xvalue, yvalue, test_size=0.2, random_state=42
    )

    # 7. Train model
    model = RandomForestRegressor(random_state=42)
    model.fit(xtrain, ytrain)

    # 8. Predict and evaluate
    predict_model = model.predict(xtest)

    st.subheader("Model Training Output")
    st.write("Sample Predictions:", predict_model[:5])

    model_r2 = r2_score(ytest, predict_model)
    st.write(f"The model R² Score: **{model_r2:.4f}**")

    mae = mean_absolute_error(ytest, predict_model)
    st.write(f"Average Prediction Error (MAE): **{mae:.2f}°C**")

    
pandas_work()
numpy_work()
Plottingwork()
Training()
