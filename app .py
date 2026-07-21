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

# 1. MUST BE THE VERY FIRST STREAMLIT COMMAND
st.set_page_config(
    page_title="Solar Power Generation Dashboard",
    page_icon="☀️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Styling
st.markdown("""
    <style>
    .main-title {
        font-size: 34px;
        font-weight: bold;
        color: #FF4B4B;
        text-align: center;
        margin-bottom: 20px;
    }
    .metric-container {
        background-color: #f0f2f6;
        padding: 15px;
        border-radius: 10px;
        text-align: center;
    }
    </style>
""", unsafe_allow_html=True)

# Data Preprocessing Helper
@st.cache_data
def get_dataset(uploaded_file):
    if uploaded_file is not None:
        try:
            return pd.read_csv(uploaded_file)
        except Exception as e:
            st.sidebar.error(f"Error reading uploaded file: {e}")

    # File fallbacks
    for filename in ["solarpowergeneration.csv", "solarpowergeneration dataset.csv", "resumes_dataset.csv"]:
        try:
            return pd.read_csv(filename)
        except FileNotFoundError:
            continue

    # Default Synthetic Dataset if no file found (prevents crash)
    cols = [
        'distance_to_solar_noon', 'temperature', 'wind_direction',
        'wind_speed', 'sky_cover', 'visibility', 'humidity',
        'average_wind_speed', 'average_pressure', 'power_generated'
    ]
    np.random.seed(42)
    dummy = pd.DataFrame(np.random.rand(100, 10), columns=cols)
    dummy['power_generated'] = dummy['power_generated'] * 5000
    return dummy

# --- SIDEBAR NAVIGATION ---
st.sidebar.title("☀️ Navigation")
app_mode = st.sidebar.radio("Select Page:", ["Project Overview", "Data Explorer & EDA", "Model Evaluation", "Live Prediction"])
st.sidebar.markdown("---")
uploaded_file = st.sidebar.file_uploader("Upload CSV Dataset", type=["csv"])

# Load Data
raw_data = get_dataset(uploaded_file)

# Clean Data
data = raw_data.copy()
for col in data.columns:
    if data[col].dtype == 'object':
        data[col] = data[col].fillna(data[col].mode()[0] if not data[col].mode().empty else "Unknown")
        le = LabelEncoder()
        data[col] = le.fit_transform(data[col].astype(str))
    else:
        data[col] = data[col].fillna(data[col].mean())

# Identify target column safely
target_col = 'power_generated' if 'power_generated' in data.columns else data.columns[-1]

# --- PAGES ---

if app_mode == "Project Overview":
    st.markdown('<div class="main-title">☀️ Solar Power Generation Forecasting</div>', unsafe_allow_html=True)
    st.success("✅ Application loaded successfully!")
    st.info("Upload your dataset from the sidebar menu to explore predictions and metrics.")

elif app_mode == "Data Explorer & EDA":
    st.subheader("📊 Exploratory Data Analysis")
    st.dataframe(data.head(10), use_container_width=True)

    col1, col2, col3 = st.columns(3)
    col1.metric("Rows Count", data.shape[0])
    col2.metric("Total Features", data.shape[1] - 1)
    col3.metric("Target Variable", target_col)

    st.markdown("---")
    st.write("##### Correlation Matrix")
    fig, ax = plt.subplots(figsize=(8, 4))
    sns.heatmap(data.corr(), annot=True, cmap='coolwarm', fmt=".2f", ax=ax)
    st.pyplot(fig)

elif app_mode == "Model Evaluation":
    st.subheader("🤖 Machine Learning Model Benchmarking")

    X = data.drop(columns=[target_col])
    y = data[target_col]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model_choice = st.selectbox("Select Model:", ["Random Forest", "Linear Regression", "Decision Tree", "KNN", "Support Vector Machine (SVM)"])

    models = {
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(random_state=42),
        "Random Forest": RandomForestRegressor(n_estimators=50, random_state=42),
        "KNN": KNeighborsRegressor(n_neighbors=5),
        "Support Vector Machine (SVM)": SVR(kernel='rbf')
    }

    model = models[model_choice]
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("MAE", f"{mean_absolute_error(y_test, y_pred):.2f}")
    c2.metric("MSE", f"{mean_squared_error(y_test, y_pred):.2f}")
    c3.metric("RMSE", f"{np.sqrt(mean_squared_error(y_test, y_pred)):.2f}")
    c4.metric("R² Score", f"{r2_score(y_test, y_pred):.4f}")

    fig, ax = plt.subplots(figsize=(6, 3))
    ax.scatter(y_test, y_pred, alpha=0.6, color='dodgerblue')
    ax.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--')
    ax.set_xlabel("Actual")
    ax.set_ylabel("Predicted")
    st.pyplot(fig)

elif app_mode == "Live Prediction":
    st.subheader("🔮 Instant Solar Generation Inference")

    with st.form("predict_form"):
        st.write("Input atmospheric telemetry data below:")
        feature_inputs = []
        feature_cols = [c for c in data.columns if c != target_col]
        
        cols = st.columns(3)
        for idx, col_name in enumerate(feature_cols):
            with cols[idx % 3]:
                val = st.number_input(f"{col_name}", value=float(data[col_name].mean()))
                feature_inputs.append(val)

        submit = st.form_submit_button("⚡ Predict Generated Power")

    if submit:
        X = data.drop(columns=[target_col])
        y = data[target_col]

        rf_model = RandomForestRegressor(n_estimators=50, random_state=42)
        rf_model.fit(X, y)

        prediction = rf_model.predict([feature_inputs])[0]

        st.markdown(f"""
        <div class="metric-container">
            <h3>Predicted Solar Power Output</h3>
            <h1 style="color:#FF4B4B;">{prediction:,.2f} Joules</h1>
        </div>
        """, unsafe_allow_html=True)
