from pathlib import Path
import pickle

import numpy as np
import pandas as pd
import streamlit as st


st.set_page_config(
    page_title="California Housing Predictor",
    page_icon="🏠",
    layout="wide"
)


@st.cache_resource
def load_model_package():
    model_path = Path(__file__).parent / "california_housing_model.pkl"
    with open(model_path, "rb") as file:
        return pickle.load(file)


package = load_model_package()
model = package["model"]
model_name = package.get("model_name", "Regression Model")
major_cities = package["major_cities"]
final_metrics = package.get("final_metrics")


def haversine_distance(
    latitude,
    longitude,
    target_latitude,
    target_longitude
):
    earth_radius = 6371

    lat1 = np.radians(latitude)
    lon1 = np.radians(longitude)
    lat2 = np.radians(target_latitude)
    lon2 = np.radians(target_longitude)

    delta_lat = lat2 - lat1
    delta_lon = lon2 - lon1

    a = (
        np.sin(delta_lat / 2) ** 2
        + np.cos(lat1)
        * np.cos(lat2)
        * np.sin(delta_lon / 2) ** 2
    )

    return 2 * earth_radius * np.arcsin(np.sqrt(a))


def create_features(data):
    data = data.copy()

    data["rooms_per_household"] = (
        data["total_rooms"] / data["households"]
    )

    data["bedrooms_per_room"] = (
        data["total_bedrooms"] / data["total_rooms"]
    )

    data["population_per_household"] = (
        data["population"] / data["households"]
    )

    temporary_distance_columns = []

    for city, coordinates in major_cities.items():
        column_name = f"distance_{city}"

        data[column_name] = haversine_distance(
            data["latitude"],
            data["longitude"],
            coordinates[0],
            coordinates[1]
        )

        temporary_distance_columns.append(column_name)

    data["distance_to_major_city"] = (
        data[temporary_distance_columns].min(axis=1)
    )

    data["nearest_major_city"] = (
        data[temporary_distance_columns]
        .idxmin(axis=1)
        .str.replace("distance_", "", regex=False)
    )

    return data.drop(columns=temporary_distance_columns)


st.title("🏠 California Housing Price Predictor")

st.write(
    """
    Enter the characteristics of a California district below.
    The app automatically creates the engineered features used
    during model training and estimates the district's median
    house value.
    """
)

st.info(
    "This is a district-level machine-learning estimate, "
    "not an individual property appraisal."
)


with st.sidebar:
    st.header("Model Information")
    st.write(f"**Final model:** {model_name}")

    st.write(
        """
        **Base models**
        - XGBoost
        - LightGBM
        - HistGradientBoosting

        **Meta-model**
        - Ridge Regression
        """
    )

    if final_metrics is not None:
        st.subheader("Final Test Performance")
        st.metric("MAE", f"${final_metrics['MAE']:,.0f}")
        st.metric("RMSE", f"${final_metrics['RMSE']:,.0f}")
        st.metric("R²", f"{final_metrics['R2']:.4f}")


st.subheader("District Information")

with st.form("housing_prediction_form"):

    col1, col2 = st.columns(2)

    with col1:
        longitude = st.number_input(
            "Longitude",
            min_value=-125.0,
            max_value=-113.0,
            value=-118.25,
            step=0.01,
            format="%.2f"
        )

        latitude = st.number_input(
            "Latitude",
            min_value=32.0,
            max_value=43.0,
            value=34.05,
            step=0.01,
            format="%.2f"
        )

        housing_median_age = st.number_input(
            "Housing Median Age",
            min_value=1,
            max_value=60,
            value=25,
            step=1
        )

        total_rooms = st.number_input(
            "Total Rooms",
            min_value=1,
            value=2500,
            step=100
        )

        total_bedrooms = st.number_input(
            "Total Bedrooms",
            min_value=1,
            value=500,
            step=50
        )

    with col2:
        population = st.number_input(
            "Population",
            min_value=1,
            value=1500,
            step=100
        )

        households = st.number_input(
            "Households",
            min_value=1,
            value=500,
            step=50
        )

        median_income = st.number_input(
            "Median Income (dataset units)",
            min_value=0.1,
            max_value=20.0,
            value=4.0,
            step=0.1,
            format="%.2f"
        )

        ocean_proximity = st.selectbox(
            "Ocean Proximity",
            [
                "<1H OCEAN",
                "INLAND",
                "NEAR BAY",
                "NEAR OCEAN"
            ]
        )

    submitted = st.form_submit_button(
        "Predict Median House Value",
        type="primary",
        use_container_width=True
    )


if submitted:

    if total_bedrooms > total_rooms:
        st.error("Total bedrooms cannot be greater than total rooms.")

    else:
        raw_input = pd.DataFrame([
            {
                "longitude": longitude,
                "latitude": latitude,
                "housing_median_age": housing_median_age,
                "total_rooms": total_rooms,
                "total_bedrooms": total_bedrooms,
                "population": population,
                "households": households,
                "median_income": median_income,
                "ocean_proximity": ocean_proximity
            }
        ])

        prediction_data = create_features(raw_input)

        predicted_value = model.predict(prediction_data)[0]

        nearest_city = (
            prediction_data["nearest_major_city"]
            .iloc[0]
            .replace("_", " ")
            .title()
        )

        distance_to_city = (
            prediction_data["distance_to_major_city"].iloc[0]
        )

        rooms_per_household = (
            prediction_data["rooms_per_household"].iloc[0]
        )

        st.divider()
        st.subheader("Prediction Result")

        st.metric(
            "Estimated Median House Value",
            f"${predicted_value:,.0f}"
        )

        result_col1, result_col2, result_col3 = st.columns(3)

        with result_col1:
            st.metric("Nearest Major City", nearest_city)

        with result_col2:
            st.metric(
                "Distance to Major City",
                f"{distance_to_city:,.1f} km"
            )

        with result_col3:
            st.metric(
                "Rooms per Household",
                f"{rooms_per_household:.2f}"
            )

        with st.expander("View engineered model features"):
            st.dataframe(
                prediction_data.T.rename(columns={0: "Value"}),
                use_container_width=True
            )


st.divider()

with st.expander("How the prediction works"):
    st.markdown(
        """
        1. The user enters the **9 original dataset variables**.
        2. The application creates:
           - rooms per household
           - bedrooms per room
           - population per household
           - distance to nearest major city
           - nearest major city
        3. The saved preprocessing pipeline prepares the variables.
        4. XGBoost, LightGBM, and HistGradientBoosting generate predictions.
        5. The Ridge meta-model combines them into the final estimate.
        """
    )

with st.expander("Model limitation"):
    st.markdown(
        """
        The source dataset represents **California geographic districts**,
        not individual properties. The target also contains a maximum value
        around **$500,001**, which limits information about the most
        expensive districts.

        This app is an educational district-level housing-value predictor,
        not a professional real-estate appraisal system.
        """
    )
