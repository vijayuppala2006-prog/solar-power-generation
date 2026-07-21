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
    page_title="Solar Power Generation Forecasting Dashboard",
    page_icon="☀️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- CUSTOM CSS FOR ENHANCED UI ---
st.markdown("""
    <style>
    .main-title {
        font-size: 38px;
        font-weight: bold;
        color: #FF4B4B;
        text-align: center;
        margin-bottom: 20px;
    }
    .metric-box {
        background-color: #f0f2f6;
        padding: 20px;
        border-radius: 12px;
        text-align: center;
        margin: 10px 0;
        box-shadow: 0 2px 5px rgba(0,0,0,0.05);
    }
    .info-card {
        background-color: #f8f9fa;
        border-left: 5px solid #FF4B4B;
        padding: 15px;
        margin-bottom: 15px;
        border-radius: 4px;
    }
    </style>
""", unsafe_allow_html=True)

# --- DATA PIPELINE & PREPROCESSING ---
@st.cache_data
def load_and_preprocess_data(file):
    df = None
    if file is not None:
        try:
            df = pd.read_csv(file)
        except Exception:
            pass
            
    if df is None:
        for filename in ["solarpowergeneration dataset.csv", "solarpowergeneration.csv"]:
            try:
                df = pd.read_csv(filename)
                break
            except Exception:
                continue

    if df is None:
        # Fallback dataset with exact schema matching user attributes
        columns = [
            'distance_to_solar_noon', 'temperature', 'wind_direction',
            'wind_speed', 'sky_cover', 'visibility', 'humidity',
            'average_wind_speed', 'average_pressure', 'power_generated'
        ]
        np.random.seed(42)
        dummy_data = np.random.rand(100, 10)
        df = pd.DataFrame(dummy_data, columns=columns)
        df['power_generated'] = df['power_generated'] * 5000

    # Missing value handling & encoding
    for col in df.columns:
        if df[col].dtype == 'object':
            df[col] = df[col].fillna(df[col].mode()[0] if not df[col].mode().empty else "Unknown")
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col].astype(str))
        else:
            df[col] = df[col].fillna(df[col].mean())

    return df

# --- SIDEBAR CONTENT ---
st.sidebar.image("https://cdn-icons-png.flaticon.com/512/3222/3222672.png", width=90)
st.sidebar.title("Navigation & Settings")
app_mode = st.sidebar.radio("Go to Page:", ["Project Overview", "Data Explorer & EDA", "Model Evaluation", "Live Prediction"])

st.sidebar.markdown("---")
uploaded_file = st.sidebar.file_uploader("Upload CSV Dataset", type=["csv"])

# Initialize data
data = load_and_preprocess_data(uploaded_file)
target_col = 'power_generated' if 'power_generated' in data.columns else data.columns[-1]

# --- PAGE 1: PROJECT OVERVIEW (ENHANCED THEORY & DETAILED INFORMATION) ---
if app_mode == "Project Overview":
    st.markdown('<div class="main-title">☀️ Solar Power Generation Forecasting System</div>', unsafe_allow_html=True)

    # Executive Summary Cards
    col_a, col_b, col_c = st.columns(3)
    col_a.metric("Domain", "Renewable Energy Analytics")
    col_b.metric("Task Type", "Supervised Regression")
    col_c.metric("Target Output", "Energy Output (Joules / 3-Hrs)")

    st.markdown("---")

    # Introduction & Background
    st.markdown("""
    ### 📖 Executive Summary & Domain Background
    Solar power generation is inherently variable because it depends directly on weather patterns and atmospheric conditions. 
    Predicting photovoltaic (PV) generation is essential for:
    * **Grid Stability & Balancing:** Preventing overloads or sudden energy shortfalls in local power grids.
    * **Energy Market Trading:** Allowing utility providers to forecast supply and optimize energy pricing.
    * **Energy Storage Management:** Scheduling optimal charge/discharge cycles for industrial battery systems.

    This platform utilizes supervised machine learning models to map atmospheric parameters (such as solar position, temperature, wind, and atmospheric pressure) to estimated electricity generation over 3-hour intervals.
    """)

    st.markdown("---")

    # Detailed Feature Description Accordion
    st.subheader("🔍 Environmental Feature Telemetry Breakdown")
    st.write("Click on any category below to inspect the theoretical impact of each variable on power generation:")

    with st.expander("☀️ Solar Geometry Variables", expanded=True):
        st.markdown("""
        * **Distance to Solar Noon (radians):** The angular deviation from peak zenith time. Solar energy output hits its theoretical maximum when the sun is directly overhead (Distance to Solar Noon ≈ 0). As this value increases, solar irradiance drops due to broader atmospheric attenuation.
        """)

    with st.expander("🌡️ Atmospheric & Thermal Conditions"):
        st.markdown("""
        * **Temperature (°C):** While higher irradiance increases temperature, excessive heat decreases photovoltaic solar panel efficiency.
        * **Humidity (%):** High humidity levels scatter solar radiation due to water vapor suspension, reducing overall panel power output.
        * **Average Barometric Pressure (inHg):** Indicates regional atmospheric stability; high pressure typically correlates with clear skies and increased irradiance.
        """)

    with st.expander("☁️ Sky Conditions & Atmospheric Clarity"):
        st.markdown("""
        * **Sky Cover Rating (0–4 Scale):** Quantifies cloud coverage levels (0 = Clear, 4 = Completely Covered). Cloud cover acts as the primary dampening factor for direct solar irradiance.
        * **Visibility (km):** Indicates atmospheric transparency. Aerosols, haze, and dust reduce visibility and block incoming beam radiation from reaching PV cells.
        """)

    with st.expander("💨 Wind Dynamics"):
        st.markdown("""
        * **Wind Speed & Average Wind Speed (m/s):** Air movement exerts a cooling effect on solar panels, lowering cell operating temperatures and helping maintain optimal electrical efficiency.
        * **Wind Direction (°):** Tracks directional air currents (0° to 360°) associated with shifting weather fronts and regional microclimates.
        """)

    st.markdown("---")

    # Machine Learning Pipeline Architecture
    st.subheader("🏗️ Machine Learning System Architecture")
    st.markdown("""
    ```
    ┌───────────────────────────┐     ┌───────────────────────────┐     ┌───────────────────────────┐
    │  Weather Telemetry Data   │ ──► │  Preprocessing & Cleaning │ ──► │ Multi-Algorithm Training  │
    │  (CSV File / User Inputs) │     │ (Missing values, Encoding)│     │  (RandomForest, SVR, etc.)│
    └───────────────────────────┘     └───────────────────────────┘     └─────────────┬─────────────┘
                                                                                      │
                                                                                      ▼
    ┌───────────────────────────┐     ┌───────────────────────────┐     ┌───────────────────────────┐
    │ Integrated User Dashboard │ ◄── │ Real-Time Power Output    │ ◄── │ Performance Benchmarking  │
    │  (Live Inference Stream)  │     │ Prediction (in Joules)    │     │  (R², MAE, RMSE Metrics)  │
    └───────────────────────────┘     └───────────────────────────┘     └───────────────────────────┘
    ```
    """)

    st.markdown("---")

    # Project Timeline / Roadmap
    st.subheader("📅 Project Implementation Roadmap")
    timeline_df = pd.DataFrame({
        "Phase": ["Phase 1: Problem Definition", "Phase 2: Data Preprocessing", "Phase 3: Exploratory Data Analysis", "Phase 4: Model Training & Tuning", "Phase 5: Streamlit Web Deployment"],
        "Key Deliverables": ["Dataset acquisition, domain research", "Null handling, outlier analysis, feature encoding", "Correlation matrix, distribution plotting", "Regression benchmarking (R2, RMSE evaluation)", "Interactive UI implementation, deployment"],
        "Status": ["Completed ✅", "Completed ✅", "Completed ✅", "Completed ✅", "Active Deployment 🚀"]
    })
    st.table(timeline_df)

# --- PAGE 2: DATA EXPLORER & EDA ---
elif app_mode == "Data Explorer & EDA":
    st.subheader("📊 Exploratory Data Analysis & Feature Dynamics")

    if uploaded_file is None:
        st.info("💡 Displaying baseline dataset. Upload a custom CSV via the sidebar to inspect custom data!")

    st.dataframe(data.head(10), use_container_width=True)

    m1, m2, m3 = st.columns(3)
    m1.metric("Total Observation Records", data.shape[0])
    m2.metric("Input Attributes", data.shape[1] - 1)
    m3.metric("Target Variable", target_col)

    st.markdown("---")

    tab1, tab2 = st.tabs(["📉 Feature Correlation Matrix", "📦 Variable Distributions & Outliers"])

    with tab1:
        st.write("##### Feature Correlation Heatmap")
        fig, ax = plt.subplots(figsize=(10, 5))
        sns.heatmap(data.corr(), annot=True, cmap='coolwarm', fmt=".2f", ax=ax)
        st.pyplot(fig)

    with tab2:
        st.write("##### Feature Inspection (Histogram & Box Plot)")
        feature_cols = [c for c in data.columns if c != target_col]
        selected_col = st.selectbox("Select Feature to Visualize:", feature_cols)
        fig, ax = plt.subplots(1, 2, figsize=(12, 4))
        sns.histplot(data[selected_col], kde=True, ax=ax[0], color='orange')
        ax[0].set_title(f"Distribution of {selected_col}")
        sns.boxplot(y=data[selected_col], ax=ax[1], color='coral')
        ax[1].set_title(f"Outliers in {selected_col}")
        st.pyplot(fig)

# --- PAGE 3: MODEL EVALUATION ---
elif app_mode == "Model Evaluation":
    st.subheader("🤖 Regression Model Benchmarking")

    X = data.drop(columns=[target_col])
    y = data[target_col]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model_choice = st.selectbox("Select Algorithm to Train & Evaluate:",
                                ["Random Forest", "Linear Regression", "Decision Tree", "KNN", "Support Vector Machine (SVM)"])

    models = {
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(random_state=42),
        "Random Forest": RandomForestRegressor(n_estimators=100, random_state=42),
        "KNN": KNeighborsRegressor(n_neighbors=5),
        "Support Vector Machine (SVM)": SVR(kernel='rbf', C=100, gamma=0.1, epsilon=0.1)
    }

    model = models[model_choice]
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, y_pred)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("MAE", f"{mae:.2f}")
    c2.metric("MSE", f"{mse:.2f}")
    c3.metric("RMSE", f"{rmse:.2f}")
    c4.metric("R² Score", f"{r2:.4f}")

    st.markdown("---")
    st.write(f"##### {model_choice}: Actual vs. Predicted Target Response Scatter")
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.scatter(y_test, y_pred, alpha=0.6, color='dodgerblue', edgecolors='k')
    ax.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
    ax.set_xlabel("Actual Power Output (Joules)")
    ax.set_ylabel("Predicted Power Output (Joules)")
    ax.set_title(f"{model_choice} Fit Assessment")
    st.pyplot(fig)

# --- PAGE 4: LIVE PREDICTION ---
elif app_mode == "Live Prediction":
    st.subheader("🔮 Real-Time Solar Output Inference Simulator")
    st.write("Adjust environmental parameters below to compute live solar power predictions.")

    X = data.drop(columns=[target_col])
    y = data[target_col]
    feature_cols = list(X.columns)

    with st.form("inference_form"):
        inputs = {}
        cols = st.columns(3)
        for idx, col_name in enumerate(feature_cols):
            with cols[idx % 3]:
                min_v = float(data[col_name].min())
                max_v = float(data[col_name].max())
                mean_v = float(data[col_name].mean())
                inputs[col_name] = st.number_input(
                    f"{col_name}",
                    value=round(mean_v, 2)
                )

        submit_btn = st.form_submit_button("⚡ Predict Generated Power")

    if submit_btn:
        prod_model = RandomForestRegressor(n_estimators=100, random_state=42)
        prod_model.fit(X, y)

        input_df = pd.DataFrame([inputs])
        prediction = prod_model.predict(input_df)[0]

        st.markdown(f"""
        <div class="metric-box">
            <h3>Predicted Solar Power Generation</h3>
            <h1 style="color:#FF4B4B;">{prediction:,.2f} Joules</h1>
            <small>Estimated production window: 3 Hours</small>
        </div>
        """, unsafe_allow_html=True)
