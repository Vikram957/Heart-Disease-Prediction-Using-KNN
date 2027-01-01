
import streamlit as st
import pandas as pd
import pickle
from pathlib import Path


# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Heart Disease Prediction",
    page_icon="❤️",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==========================================
# 2. FILE PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "knn_model.pkl"
SCALER_PATH = BASE_DIR / "scaler.pkl"


# ==========================================
# 3. CUSTOM CSS
# ==========================================

st.markdown("""
<style>

/* ==========================================
   MAIN BACKGROUND
========================================== */

.stApp {
    background-color: #0b1020;
    color: #f1f5f9;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1400px;
}

/* ==========================================
   SIDEBAR
========================================== */

[data-testid="stSidebar"] {
    background-color: #151c2e;
    border-right: 1px solid #29344a;
}

[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3 {
    color: #ffffff !important;
}

/* ==========================================
   HEADINGS AND TEXT
========================================== */

h1, h2, h3 {
    color: #f8fafc !important;
}

p {
    color: #cbd5e1;
}

.stApp [data-testid="stWidgetLabel"] p {
    color: #dbe4f0 !important;
    font-weight: 500;
}

/* ==========================================
   NUMBER INPUT - DARK BACKGROUND
========================================== */

.stApp div[data-testid="stNumberInput"] div[data-baseweb="input"] {
    background-color: #19243a !important;
    border: 1px solid #35435c !important;
    border-radius: 9px !important;
}

.stApp div[data-testid="stNumberInput"] input {
    background-color: #19243a !important;
    color: #ffffff !important;
    -webkit-text-fill-color: #ffffff !important;
    caret-color: #ff4057 !important;
    font-size: 16px !important;
}

/* Number input buttons */

.stApp div[data-testid="stNumberInput"] button {
    background-color: #19243a !important;
    color: #ffffff !important;
}

/* ==========================================
   SELECTBOX - DARK BACKGROUND
========================================== */

/* Main selectbox container */

.stApp div[data-testid="stSelectbox"] div[data-baseweb="select"] > div {
    background-color: #19243a !important;
    border: 1px solid #35435c !important;
    border-radius: 9px !important;
    color: #ffffff !important;
}

/* Selectbox inner elements */

.stApp div[data-testid="stSelectbox"] div[data-baseweb="select"] div {
    background-color: #19243a !important;
}

/* Selected value */

.stApp div[data-testid="stSelectbox"] span {
    color: #ffffff !important;
    -webkit-text-fill-color: #ffffff !important;
}

/* Dropdown arrow */

.stApp div[data-testid="stSelectbox"] svg {
    color: #ffffff !important;
    fill: #ffffff !important;
}

/* ==========================================
   DROPDOWN MENU
========================================== */

/* Dropdown popup */

div[data-baseweb="popover"] {
    background-color: #19243a !important;
}

div[data-baseweb="popover"] div[data-baseweb="menu"] {
    background-color: #19243a !important;
}

/* Dropdown options */

div[data-baseweb="popover"] li {
    background-color: #19243a !important;
    color: #ffffff !important;
}

/* Dropdown option text */

div[data-baseweb="popover"] li span {
    color: #ffffff !important;
}

/* Dropdown hover */

div[data-baseweb="popover"] li:hover {
    background-color: #35435c !important;
}

/* Selected dropdown option */

div[data-baseweb="popover"] li[aria-selected="true"] {
    background-color: #293750 !important;
    color: #ffffff !important;
}

/* ==========================================
   INPUT FOCUS EFFECT
========================================== */

.stApp div[data-testid="stNumberInput"] div[data-baseweb="input"]:focus-within,
.stApp div[data-testid="stSelectbox"] div[data-baseweb="select"]:focus-within {
    border-color: #ff4057 !important;
    box-shadow: 0 0 0 1px #ff4057 !important;
}

/* ==========================================
   FORM BUTTON
========================================== */

.stFormSubmitButton button {
    background: linear-gradient(90deg, #e5253d, #ff4057);
    color: white !important;
    border: none;
    border-radius: 10px;
    padding: 13px;
    font-weight: 700;
    font-size: 16px;
    width: 100%;
}

.stFormSubmitButton button:hover {
    background: #c91d35;
    color: white !important;
    border: none;
}

/* ==========================================
   OTHER BUTTONS
========================================== */

.stButton button {
    border-radius: 9px;
}

/* ==========================================
   DIVIDER
========================================== */

hr {
    border-color: #293750;
}

/* ==========================================
   FOOTER
========================================== */

.footer-text {
    text-align: center;
    color: #8290a8;
    padding: 20px;
    font-size: 13px;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# 4. LOAD MODEL AND SCALER
# ==========================================

@st.cache_resource
def load_model():

    with open(MODEL_PATH, "rb") as file:
        model = pickle.load(file)

    with open(SCALER_PATH, "rb") as file:
        scaler = pickle.load(file)

    return model, scaler


try:

    model, scaler = load_model()

except FileNotFoundError as e:

    st.error(f"File not found: {e.filename}")

    st.info(
        "Make sure knn_model.pkl and scaler.pkl "
        "are present in your project folder."
    )

    st.stop()


# ==========================================
# 5. SIDEBAR NAVIGATION
# ==========================================

with st.sidebar:

    st.title("❤️")

    st.markdown("## Heart Disease")
    st.markdown("### Prediction System")

    st.divider()

    page = st.radio(
        "NAVIGATION",
        [
            "🏠 Home",
            "🧠 About Model",
            "⚙️ How It Works"
        ],
        label_visibility="collapsed"
    )

    st.divider()

    st.markdown("### 🛠️ Technology")

    st.markdown("""
    - Python
    - Streamlit
    - Scikit-learn
    - Pandas
    - StandardScaler
    - K-Nearest Neighbors
    """)

    st.divider()

    st.caption(
        "An educational Machine Learning project."
    )


# ==========================================
# 6. HOME PAGE
# ==========================================

if page == "🏠 Home":

    # Hero section

    with st.container(border=True):

        st.title("❤️ Heart Disease Prediction System")

        st.write(
            "Machine Learning powered classification system "
            "using the K-Nearest Neighbors algorithm."
        )

        st.caption(
            "Enter patient information to generate a model prediction."
        )

    st.write("")

    st.subheader("👤 Patient Information")

    # ======================================
    # PATIENT INPUT FORM
    # ======================================

    with st.form("patient_form"):

        col1, col2 = st.columns(2, gap="large")

        # ----------------------------------
        # BASIC INFORMATION
        # ----------------------------------

        with col1:

            st.markdown("### 🩺 Basic Information")

            age = st.number_input(
                "Age",
                min_value=1,
                max_value=120,
                value=45
            )

            sex = st.selectbox(
                "Sex",
                [0, 1],
                format_func=lambda x:
                "Female (0)" if x == 0 else "Male (1)"
            )

            cp = st.selectbox(
                "Chest Pain Type (cp)",
                [0, 1, 2, 3]
            )

            trestbps = st.number_input(
                "Resting Blood Pressure (trestbps)",
                min_value=50,
                max_value=250,
                value=120
            )

            chol = st.number_input(
                "Serum Cholesterol (chol)",
                min_value=50,
                max_value=700,
                value=200
            )

            fbs = st.selectbox(
                "Fasting Blood Sugar (fbs)",
                [0, 1],
                format_func=lambda x:
                "False (0)" if x == 0 else "True (1)"
            )

            restecg = st.selectbox(
                "Resting ECG (restecg)",
                [0, 1, 2]
            )

        # ----------------------------------
        # HEART MEASUREMENTS
        # ----------------------------------

        with col2:

            st.markdown("### ❤️ Heart Measurements")

            thalach = st.number_input(
                "Maximum Heart Rate (thalach)",
                min_value=50,
                max_value=250,
                value=150
            )

            exang = st.selectbox(
                "Exercise Induced Angina (exang)",
                [0, 1],
                format_func=lambda x:
                "No (0)" if x == 0 else "Yes (1)"
            )

            oldpeak = st.number_input(
                "ST Depression (oldpeak)",
                min_value=0.0,
                max_value=10.0,
                value=1.0,
                step=0.1
            )

            slope = st.selectbox(
                "Slope",
                [0, 1, 2]
            )

            ca = st.selectbox(
                "Number of Major Vessels (ca)",
                [0, 1, 2, 3, 4]
            )

            thal = st.selectbox(
                "Thalassemia (thal)",
                [0, 1, 2, 3]
            )

        st.divider()

        predict_button = st.form_submit_button(
            "❤️ Predict Heart Disease",
            use_container_width=True
        )

    # ======================================
    # PREDICTION
    # ======================================

    if predict_button:

        feature_names = [
            'age',
            'sex',
            'cp',
            'trestbps',
            'chol',
            'fbs',
            'restecg',
            'thalach',
            'exang',
            'oldpeak',
            'slope',
            'ca',
            'thal'
        ]

        # Create input DataFrame

        input_data = pd.DataFrame(
            [[
                age,
                sex,
                cp,
                trestbps,
                chol,
                fbs,
                restecg,
                thalach,
                exang,
                oldpeak,
                slope,
                ca,
                thal
            ]],
            columns=feature_names
        )

        # Apply saved StandardScaler

        scaled_data = scaler.transform(input_data)

        # Predict using KNN

        prediction = model.predict(scaled_data)[0]

        st.divider()

        st.subheader("📊 Prediction Result")

        if prediction == 0:

            st.success(
                "✅ No Heart Disease Detected"
            )

            st.write(
                "The model classified this patient into class 0."
            )

        elif prediction == 1:

            st.error(
                "⚠️ Heart Disease Detected"
            )

            st.write(
                "The model classified this patient into class 1."
            )

        else:

            st.warning(
                f"Unexpected prediction class: {prediction}"
            )

        st.info(
            "Educational use only. This prediction is not a "
            "medical diagnosis or a substitute for professional "
            "medical evaluation."
        )


# ==========================================
# 7. ABOUT MODEL PAGE
# ==========================================

elif page == "🧠 About Model":

    st.title("🧠 About the Machine Learning Model")

    st.write(
        "This project uses the K-Nearest Neighbors algorithm "
        "for heart disease classification."
    )

    st.divider()

    st.subheader("Model Information")

    col1, col2 = st.columns(2)

    with col1:

        st.metric(
            "Algorithm",
            "KNN"
        )

        st.metric(
            "Input Features",
            "13"
        )

    with col2:

        st.metric(
            "Problem Type",
            "Classification"
        )

        st.metric(
            "Preprocessing",
            "StandardScaler"
        )

    st.divider()

    st.subheader("📋 Input Features")

    feature_table = pd.DataFrame({

        "Feature": [
            "age",
            "sex",
            "cp",
            "trestbps",
            "chol",
            "fbs",
            "restecg",
            "thalach",
            "exang",
            "oldpeak",
            "slope",
            "ca",
            "thal"
        ],

        "Description": [
            "Age of patient",
            "Sex",
            "Chest pain type",
            "Resting blood pressure",
            "Serum cholesterol",
            "Fasting blood sugar",
            "Resting ECG results",
            "Maximum heart rate",
            "Exercise induced angina",
            "ST depression",
            "Slope of peak exercise ST segment",
            "Major vessels",
            "Thalassemia"
        ]

    })

    st.dataframe(
        feature_table,
        use_container_width=True,
        hide_index=True
    )


# ==========================================
# 8. HOW IT WORKS PAGE
# ==========================================

elif page == "⚙️ How It Works":

    st.title("⚙️ How the Prediction System Works")

    st.write(
        "The application follows these steps to generate a prediction."
    )

    st.divider()

    with st.container(border=True):

        st.subheader("01. 👤 Patient Data")

        st.write(
            "Collect 13 input features from the user "
            "through the Streamlit interface."
        )

    with st.container(border=True):

        st.subheader("02. 📊 Feature Scaling")

        st.write(
            "Apply the previously fitted StandardScaler "
            "to transform the input features."
        )

    with st.container(border=True):

        st.subheader("03. 🤖 KNN Classification")

        st.write(
            "The trained KNN classifier predicts the class "
            "based on its nearest training samples."
        )

    with st.container(border=True):

        st.subheader("04. 📈 Prediction Result")

        st.write(
            "Display the predicted class in the Streamlit application."
        )

    st.divider()

    st.info(
        "The model and scaler are loaded from previously "
        "saved pickle files. The model is not retrained "
        "when the application starts."
    )


# ==========================================
# 9. FOOTER
# ==========================================

st.divider()

st.caption(
    "❤️ Heart Disease Prediction System | "
    "Built with Python, Machine Learning & Streamlit"
)

st.caption(
    "Educational project - Not intended for medical diagnosis."
)
