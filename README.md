# 🌸 BloomCare – Breast Cancer Awareness & Classification

**Where Data Meets Care, and Innovation Meets Hope.**

BloomCare is an educational machine learning project that demonstrates how machine learning can be used to classify breast cancer cases as Benign or Malignant using numerical diagnostic features.

The project combines data preprocessing, exploratory data analysis, machine learning experimentation, model evaluation, and an interactive Gradio application.

## 🌐 Live Demo

Explore BloomCare here:

https://bloomcare-public-demo.onrender.com

Note: This is an educational demonstration using preloaded sample data only. It is not intended for medical diagnosis.

## 🎯 Project Objectives

- Explore and understand breast cancer diagnostic data.
- Perform data cleaning and exploratory data analysis (EDA).
- Train and compare machine learning models.
- Build a classification model to distinguish between Benign and Malignant cases.
- Develop an interactive interface using Gradio.
- Promote awareness of how machine learning can support research and education in healthcare.

## 📊 Dataset

This project uses the **Wisconsin Diagnostic Breast Cancer (WDBC) dataset**.

The dataset contains 30 numerical features extracted from digitized images of fine needle aspirates of breast masses.

These features are grouped into:
- Mean features
- Standard error features
- Worst features

## 🧠 Machine Learning Approach

The project follows these stages:

1. Data loading and exploration
2. Data cleaning and preprocessing
3. Exploratory Data Analysis
4. Feature analysis
5. Model training and experimentation
6. Hyperparameter tuning
7. Final model selection
8. Model evaluation
9. Gradio application integration

The final implementation uses a Support Vector Machine (SVM) pipeline.

## 📈 Model Performance

The final model achieved the following results on the held-out test dataset:

| Metric | Score |
|---|---:|
| Accuracy | 97.37% |
| Precision | 100% |
| Recall | 92.86% |
| F1-score | 96.30% |
| ROC-AUC | 99.27% |

These results represent performance on the project's test dataset and should not be interpreted as clinical validation.

## 💻 Application Features

BloomCare provides:

- Interactive Gradio-based interface.
- CSV upload option for model assessment.
- Downloadable sample CSV for testing.
- Manual entry of 30 numerical features for developer/testing purposes.
- Model-generated Benign or Malignant classification.
- Prediction confidence display.
- Additional project information and dashboard pages.

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Gradio
- Joblib
- Jupyter Notebook

## 🚀 How to Run the Project

### 1. Clone the repository

```bash
git clone https://github.com/Mousumi-Gouda/BloomCare.git
```

### 2. Navigate to the project folder

```bash
cd BloomCare
```

### 3. Install the required libraries

```bash
pip install -r requirements.txt
```

### 4. Open the final model notebook

Open `03_Final_model (2) (1).ipynb` using Jupyter Notebook or JupyterLab.

### 5. Run the application

Execute the notebook cells in order, including the Gradio application section.

Make sure the trained model file `breast_cancer_svm_pipeline.joblib` is available in the project folder.

## ⚠️ Disclaimer

BloomCare is an educational machine learning demonstration developed for academic and learning purposes.

It is **not a medical diagnostic tool** and must not be used to diagnose, screen, or make treatment decisions.

The application expects numerical features from the WDBC dataset. It does not directly interpret prescriptions, mammograms, scans, or ordinary medical reports.

Always consult qualified healthcare professionals for medical advice and diagnosis.

## 👩‍💻 Project Information

**Project Name:** BloomCare

**Domain:** Machine Learning | Healthcare Awareness

**Model:** Support Vector Machine (SVM)

**Interface:** Gradio

**Development Environment:** Jupyter Notebook

---

## 📸 Application Screenshots

### Original Application Screenshots
#### 1. Landing Page
![BloomCare Landing Page](screenshots/landing-page.png)

#### 2. Home Page
![BloomCare Home Page](screenshots/home-page.png)

#### 3. ML Assessment – CSV Upload & Prediction
![BloomCare CSV Prediction](screenshots/csv-prediction.png)

#### 4. Manual Feature Entry
![BloomCare Manual Entry](screenshots/manual-entry.png)

### Live Public Demo 
BloomCare is also available as a deployed public educational demonstration.
#### 1. BloomCare Home Page
![BloomCare Home Page](screenshots/live-homepage.png)

#### 2. Preloaded Sample Dataset and Prediction Result
![BloomCare Preloaded Sample Dataset and Prediction Result](screenshots/live-prediction.png)

#### 3. Model Information and Educational & Medical Disclaimer
![BloomCare Model Information and Educational & Medical Disclaimer](screenshots/live-model-disclaimer.png)
