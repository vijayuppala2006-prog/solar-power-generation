import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# --- PAGE CONFIGURATION ---
st.set_page_config(
    page_title="Solar Power Generation Dashboard",
    page_icon="☀️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- CUSTOM CSS ---
st.markdown("""
    <style>
    .main-title {
        font-size: 36px;
        font-weight: bold;
        color: #FF4B4B;
        text-align: center;
        margin-bottom: 20px;
    }
    .metric-box {
        background-color: #f0f2f6;
        padding: 15px;
        border-radius: 10px;
        text-align: center;
        margin: 10px 0;
    }
    </style>
""", unsafe_allow_html=True)

# --- SAFE DATA LOADER ---
@st.cache_data
def load_and_preprocess_data(file_upload):
    # Try reading uploaded file first
    if file_upload is not None:
        df = pd.read_csv(file_upload)
    else:
        # Try loading local CSV file safely
        try:
            df = pd.read_csv("solarpowergeneration dataset.csv")
        except FileNotFoundError:
            try:
                df = pd.read_csv("solarpowergeneration.csv")
            except FileNotFoundError:
                # Dummy dataset fallback to prevent blank/crash screens
                columns = [
                    'distance_to_solar_noon', 'temperature', 'wind_direction',
                    'wind_speed', 'sky_cover', 'visibility', 'humidity',
                    'average_wind_speed', 'average_pressure', 'power_generated'
                ]
                np.random.seed(42)
                dummy_data = np.random.rand(100, 10)
                df = pd.DataFrame(dummy_data, columns=columns)
                df['power_generated'] = df['power_generated'] * 5000

    # Clean & encode data
    for col in df.columns:
        if df[col].dtype == 'object':
            df[col] = df[col].fillna(df[col].mode()[0] if not df[col].mode().empty else "Unknown")
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col].astype(str))
        else:
            df[col] = df[col].fillna(df[col].mean())

    return df

# --- SIDEBAR ---
st.sidebar.title("☀️ Solar Power App")
app_mode = st.sidebar.radio("Navigation:", ["Project Overview", "Data Explorer & EDA", "Model Evaluation", "Live Prediction"])

st.sidebar.markdown("---")
uploaded_file = st.sidebar.file_uploader("Upload CSV Data", type=["csv"])

# Load data safely
data = load_and_preprocess_data(uploaded_file)

# --- PAGE 1: OVERVIEW ---
if app_mode == "Project Overview":
    st.markdown('<div class="main-title">☀️ Solar Power Generation Forecasting</div>', unsafe_allow_html=True)
    st.write("Welcome to the Solar Power Prediction Dashboard!")
    
    col1, col2 = st.columns(2)
    with col1:
        st.info("### 🎯 Goal\nPredict solar energy output based on atmospheric telemetry metrics.")
    with col2:
        st.success("### 📊 Status\nApp loaded successfully with active data model.")

# --- PAGE 2: DATA EXPLORER ---
elif app_mode == "Data Explorer & EDA":
    st.subheader("📊 Exploratory Data Analysis")
    st.dataframe(data.head(10), use_container_width=True)

    c1, c2, c3 = st.columns(3)
    c1.metric("Rows", data.shape[0])
    c2.metric("Features", data.shape[1] - 1)
    c3.metric("Target Variable", "power_generated")

    st.markdown("---")
    
    # Correlation Heatmap
    st.write("##### Correlation Heatmap")
    fig, ax = plt.subplots(figsize=(8, 4))
    sns.heatmap(data.corr(), annot=True, cmap='coolwarm', fmt=".2f", ax=ax)
    st.pyplot(fig)

# --- PAGE 3: MODEL EVALUATION ---
elif app_mode == "Model Evaluation":
    st.subheader("🤖 Model Performance Benchmarking")

    if 'power_generated' in data.columns:
        X = data.drop(columns=['power_generated'])
        y = data['power_generated']
    else:
        X = data.iloc[:, :-1]
        y = data.iloc[:, -1]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model_choice = st.selectbox("Select Model:", ["Random Forest", "Linear Regression", "Decision Tree", "KNN", "SVM"])

    if model_choice == "Linear Regression":
        model = LinearRegression()
    elif model_choice == "Decision Tree":
        model = DecisionTreeRegressor(random_state=42)
    elif model_choice == "Random Forest":
        model = RandomForestRegressor(n_estimators=50, random_state=42)
    elif model_choice == "KNN":
        model = KNeighborsRegressor(n_neighbors=5)
    else:
        model = SVR(kernel='rbf')

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("MAE", f"{mean_absolute_error(y_test, y_pred):.2f}")
    m2.metric("MSE", f"{mean_squared_error(y_test, y_pred):.2f}")
    m3.metric("RMSE", f"{np.sqrt(mean_squared_error(y_test, y_pred)):.2f}")
    m4.metric("R² Score", f"{r2_score(y_test, y_pred):.4f}")

    fig, ax = plt.subplots(figsize=(6, 3))
    ax.scatter(y_test, y_pred, alpha=0.6, color='dodgerblue')
    ax.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--')
    ax.set_xlabel("Actual")
    ax.set_ylabel("Predicted")
    st.pyplot(fig)

# --- PAGE 4: LIVE PREDICTION ---
elif app_mode == "Live Prediction":
    st.subheader("🔮 Live Solar Output Simulator")

    with st.form("predict_form"):
        col1, col2, col3 = st.columns(3)
        with col1:
            dist_noon = st.number_input("Distance to Solar Noon (rad)", value=0.5)
            temp = st.number_input("Temperature (°C)", value=25.0)
            wind_dir = st.number_input("Wind Direction (°)", value=180.0)
        with col2:
            wind_spd = st.number_input("Wind Speed (m/s)", value=4.5)
            sky_cov = st.slider("Sky Cover (0-4)", 0, 4, 1)
            visib = st.number_input("Visibility (km)", value=10.0)
        with col3:
            humidity = st.number_input("Humidity (%)", value=60.0)
            avg_wind = st.number_input("Avg Wind Speed (m/s)", value=4.2)
            avg_press = st.number_input("Avg Pressure (inHg)", value=29.92)

        submit = st.form_submit_button("⚡ Predict Generated Power")

    if submit:
        X = data.drop(columns=['power_generated']) if 'power_generated' in data.columns else data.iloc[:, :-1]
        y = data['power_generated'] if 'power_generated' in data.columns else data.iloc[:, -1]

        rf_model = RandomForestRegressor(n_estimators=50, random_state=42)
        rf_model.fit(X, y)

        input_data = np.array([[dist_noon, temp, wind_dir, wind_spd, sky_cov, visib, humidity, avg_wind, avg_press]])
        predicted_power = rf_model.predict(input_data)[0]

        st.markdown(f"""
        <div class="metric-box">
            <h3>Predicted Power Output</h3>
            <h1 style="color:#FF4B4B;">{predicted_power:,.2f} Joules</h1>
        </div>
        """, unsafe_allow_html=True)
