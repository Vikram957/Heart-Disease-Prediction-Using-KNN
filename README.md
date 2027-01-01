# ❤️ Heart Disease Prediction Using K-Nearest Neighbors (KNN)

<p align="center">
  **A Machine Learning-powered Heart Disease Classification System**
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/Scikit--Learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white" />
  <img src="https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" />
  <img src="https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white" />
  <img src="https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white" />
</p>

---

## 📌 Project Overview

Heart Disease Prediction is a Machine Learning classification project that predicts the presence or absence of heart disease based on patient health-related parameters.

This project uses the **K-Nearest Neighbors (KNN)** algorithm, a supervised Machine Learning algorithm, to classify patient data into two classes.

A user-friendly web application is developed using **Streamlit**, allowing users to enter patient information and receive predictions through an interactive interface.

The trained KNN model and StandardScaler are saved separately using Python Pickle and integrated into the Streamlit application.

## 🎯 Project Objectives

- Develop a Machine Learning classification model using KNN.
- Perform data preprocessing and feature scaling.
- Apply StandardScaler to standardize input features.
- Train and save the KNN classification model.
- Build an interactive web interface using Streamlit.
- Integrate the trained model into a real-time prediction application.

## 🛠️ Tech Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| NumPy | Numerical computations |
| Pandas | Data manipulation and analysis |
| Matplotlib / Seaborn | Data visualization |
| Scikit-learn | Machine Learning and preprocessing |
| StandardScaler | Feature scaling |
| K-Nearest Neighbors | Classification algorithm |
| Streamlit | Web application development |
| Pickle | Model and scaler serialization |
| VS Code | Development environment |

## 🧠 Machine Learning Algorithm

### K-Nearest Neighbors (KNN)

K-Nearest Neighbors is a supervised Machine Learning algorithm used for classification and regression tasks.

In this project, KNN is used for binary classification.

**How KNN works:**

1. Accepts new patient input data.
2. Calculates distances between the new data point and training samples.
3. Identifies the K nearest neighbors.
4. Determines the predicted class based on the neighbors' votes.
5. Returns the classification result.

### Feature Scaling

The project uses **StandardScaler** to standardize numerical features before passing them to the KNN model.

Standardization formula:

Z = (X - μ) / σ

Where:
- X = Original feature value
- μ = Mean of the feature
- σ = Standard deviation

The same fitted scaler is reused during prediction to maintain consistency between training and testing data.

## 📊 Input Features

The model uses 13 input features:

| Feature | Description |
|---|---|
| age | Age of the patient |
| sex | Sex |
| cp | Chest pain type |
| trestbps | Resting blood pressure |
| chol | Serum cholesterol |
| fbs | Fasting blood sugar |
| restecg | Resting electrocardiographic results |
| thalach | Maximum heart rate achieved |
| exang | Exercise-induced angina |
| oldpeak | ST depression induced by exercise |
| slope | Slope of peak exercise ST segment |
| ca | Number of major vessels |
| thal | Thalassemia |

## ✨ Application Features

- Interactive and user-friendly Streamlit interface.
- Patient information input form.
- 13 health-related input features.
- Automated feature scaling using StandardScaler.
- Trained KNN model integration.
- Instant classification predictions.
- Separate model and scaler loading.
- Professional dark-themed dashboard.
- Dedicated About Model and How It Works sections.

## ⚙️ Project Workflow

```text
       Dataset
          |
          v
   Data Preprocessing
          |
          v
   Exploratory Data Analysis
          |
          v
     Feature Selection
          |
          v
    Feature Scaling
   (StandardScaler)
          |
          v
   Train-Test Split
          |
          v
    KNN Model Training
          |
          v
    Model Evaluation
          |
          v
   Save Model & Scaler
          |
          v
    Streamlit UI
          |
          v
   Patient Information
          |
          v
    Apply StandardScaler
          |
          v
     KNN Prediction
          |
          v
    Prediction Result
```

## 📁 Repository Structure

```text
Heart-Disease-Prediction-Using-KNN/
│
├── app.py
├── knn_model.pkl
├── scaler.pkl
├── requirements.txt
├── README.md
│
└── screenshots/
    └── dashboard.png
```

## 🚀 Installation and Setup

Follow these steps to run the project locally.

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/Heart-Disease-Prediction-Using-KNN.git
```

### 2. Navigate to the Project Directory

```bash
cd Heart-Disease-Prediction-Using-KNN
```

### 3. Create a Virtual Environment (Recommended)

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the Streamlit Application

```bash
streamlit run app.py
```

The application will open in your browser.

## 📸 Application Screenshots

### 🏠 Home Page

![Heart Disease Prediction Home Page](screenshots/Screenshot%202027-01-01%20212656.png)

### 📊 Prediction Result

![Heart Disease Prediction Result](screenshots/Screenshot%202027-01-01%20212812.png)

## 📈 Model Evaluation

The model is evaluated using classification metrics.

| Evaluation Metric | Description |
|---|---|
| Accuracy | Overall correct predictions |
| Precision | Correct positive predictions among predicted positives |
| Recall | Correct positive predictions among actual positives |
| F1-Score | Harmonic mean of precision and recall |
| Confusion Matrix | Comparison of actual and predicted classes |

**Model Performance:**

- Algorithm: K-Nearest Neighbors
- Preprocessing: StandardScaler
- Problem Type: Binary Classification

> Add your actual evaluation scores after checking your model's test results.

## 🔮 Future Improvements

- Experiment with different K values.
- Perform hyperparameter tuning using GridSearchCV.
- Compare KNN with Logistic Regression, SVM and Random Forest.
- Improve model performance through feature selection.
- Add prediction probability visualization.
- Deploy the application using Streamlit Community Cloud.

## ⚠️ Disclaimer

This project is developed for educational and learning purposes only.

The predictions generated by this application are not medical diagnoses and should not be used as a substitute for professional medical advice, diagnosis, or treatment.

## 👨‍💻 Author

**Vikram Singh**

Aspiring AI/ML Engineer | Python | Machine Learning | Data Science

Final-year B.Tech Computer Science student passionate about Machine Learning, Artificial Intelligence, and developing practical applications using Python.

- GitHub: [Your GitHub Profile](https://github.com/YOUR_USERNAME)
- LinkedIn: [Your LinkedIn Profile](YOUR_LINKEDIN_URL)

---

<p align="center">
  **If you find this project interesting, consider giving it a ⭐**
</p>

<p align="center">
  Made with ❤️ using Python and Machine Learning
</p>
