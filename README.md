# 🚀 Predictive Model Development & Evaluation Pipeline

An end-to-end machine learning model development, evaluation, and deployment pipeline powered by **Python**, **FastAPI**, **Scikit-Learn**, **XGBoost**, and a modern **React (Vite + Tailwind CSS)** dashboard interface.

---

## 🌟 Key Features

- **📤 Dataset Ingestion & Validation**: Upload tabular CSV datasets with automatic file format validation, schema detection, shape inspection, and top 5 rows preview.
- **🧹 Automated Data Cleaning & Preprocessing**:
  - Duplicate row removal and index resetting.
  - Numerical missing value imputation (`median`, `mean`, `zero`).
  - Categorical missing value imputation (`mode`, `missing` flag).
  - Feature encoding (Label Encoding for ordinal targets, One-Hot Encoding for nominal features).
  - Feature scaling using `StandardScaler`.
- **⚡ Multi-Model Training Suite**: Fits multiple algorithms simultaneously across **Classification** and **Regression** tasks:
  - *Linear Regression* & *Logistic Regression*
  - *Decision Tree Classifier / Regressor*
  - *Random Forest Classifier / Regressor*
  - *XGBoost Classifier / Regressor*
- **📊 Comprehensive Evaluation Dashboard**: Calculates Accuracy, Precision, Recall, F1 Score, ROC-AUC, RMSE, MAE, and R² Score, outputting standardized JSON reports.
- **🏆 Champion Model Selection**: Ranks candidate models against primary target metrics and automatically serializes the winning model to `models/trained/best_model.pkl` using **Joblib**.
- **🔮 Real-Time & Batch Inference Engine**: Accepts new test CSV datasets or single feature payload requests and returns predicted target labels and probability distributions as JSON.

---

## 🛠️ Technology Stack

### Backend & Machine Learning
- **Python 3.11**
- **FastAPI** & **Uvicorn** (ASGI REST API Server)
- **Scikit-Learn** & **XGBoost** (Machine Learning Algorithms)
- **Pandas** & **NumPy** (Data Processing & Numerical Operations)
- **Joblib** (Model Serialization)

### Frontend & User Interface
- **React 18** & **Vite**
- **Tailwind CSS** & **Lucide React Icons**
- **Axios** (API Client Integration)

### Containerization & Deployment
- **Docker** & **Docker Compose**
- **Nginx** (Production Frontend Server)

---

## 📂 Project Structure

```text
Predictive_Model_Pipeline/
├── Dockerfile                      # Root Dockerfile for Python FastAPI backend container
├── docker-compose.yml              # Multi-container orchestration (Backend + React + Nginx)
├── .gitignore                      # Git tracking exclusion configuration
├── .dockerignore                   # Docker build context ignore file
├── requirements.txt                # Python backend dependencies
├── README.md                       # Project documentation
│
├── backend/                        # FastAPI REST API & Machine Learning Engine
│   ├── __init__.py                 # Backend package initialization
│   ├── main.py                     # FastAPI REST API server routes
│   ├── data_loader.py              # Ingests, validates, & previews raw CSV datasets
│   ├── preprocessing.py           # Missing value imputation, label/one-hot encoding, StandardScaler
│   ├── training.py                 # Multi-model training engine (Linear/Logistic Reg, Trees, Forest, XGBoost)
│   ├── evaluation.py               # Metrics calculator (Accuracy, Precision, Recall, F1, ROC-AUC, RMSE, MAE, R²)
│   ├── model_selection.py          # Benchmark comparison & champion model selection (saves best_model.pkl)
│   ├── prediction.py               # Inference engine loading best_model.pkl
│   └── utils.py                    # Path helpers, logging, & IO utilities
│
├── frontend/                       # React User Interface (Vite + Tailwind CSS)
│   ├── Dockerfile                  # Multi-stage Docker build (Vite -> Nginx)
│   ├── package.json                # Frontend dependencies
│   ├── vite.config.js              # Vite server & build configuration
│   ├── tailwind.config.js          # Tailwind CSS configuration
│   ├── index.html                  # HTML entry point
│   └── src/
│       ├── main.jsx                # React entry point
│       ├── App.jsx                 # Main layout & router state manager
│       ├── api.js                  # Axios HTTP client connecting to FastAPI backend
│       ├── index.css               # Tailwind CSS directives & custom styling
│       ├── components/
│       │   └── Navbar.jsx          # Top navigation bar
│       └── pages/
│           ├── UploadDatasetPage.jsx      # Step 1: CSV dataset upload
│           ├── DatasetPreviewPage.jsx     # Step 2: Column preview & data cleaning
│           ├── TrainModelsPage.jsx        # Step 3: Target variable selection & model training
│           ├── EvaluationDashboardPage.jsx# Step 4: Leaderboard & evaluation report
│           └── PredictionPage.jsx         # Step 5: Test dataset inference & JSON predictions
│
├── datasets/                       # Data storage directory
│   ├── raw/                        # Ingested raw source CSV files
│   ├── processed/                  # Cleaned & transformed datasets
│   └── split/                      # Train/test split partitions
│
├── models/                         # Serialized ML model artifacts
│   └── trained/                    # Stores champion model (best_model.pkl)
│
└── reports/                        # Performance evaluation outputs
    ├── figures/                    # Visualization plots
    └── metrics/                    # Saved JSON benchmark reports (evaluation_report.json)
```

---

## ⚡ Quick Start & Local Setup

### Prerequisites
- **Python 3.10+**
- **Node.js 18+** & **npm**

### 1. Backend Setup (FastAPI)
```bash
# Clone the repository
git clone https://github.com/bholonathreddy36/Predictive_Model_Pipeline.git
cd Predictive_Model_Pipeline

# Install Python dependencies
pip install -r requirements.txt

# Start FastAPI Uvicorn backend server
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
```
*API Swagger Documentation is available at [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)*

### 2. Frontend Setup (React + Vite)
In a new terminal window:
```bash
# Navigate to frontend folder
cd frontend

# Install Node dependencies
npm install

# Start Vite dev server
npm run dev
```
*Open your browser and navigate to [http://localhost:3000](http://localhost:3000)*

---

## 🐳 Docker Deployment

Run the entire application stack (FastAPI Backend + React Nginx Frontend) in containerized environments with a single command:

```bash
docker-compose up --build
```

- **React Web UI Dashboard**: [http://localhost:3000](http://localhost:3000)
- **FastAPI Backend Server**: [http://localhost:8000](http://localhost:8000)

To stop the containers:
```bash
docker-compose down
```

---

## 🔌 REST API Endpoints Reference

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/` | API status check & welcome message. |
| `POST` | `/api/upload-dataset` | Ingests uploaded CSV file & returns shape/preview. |
| `GET` | `/api/dataset-summary` | Returns column list, missing value counts, and top 5 rows. |
| `POST` | `/api/preprocess` | Applies duplicate removal, missing value imputation, and feature scaling. |
| `POST` | `/api/train` | Trains model suite, ranks leaderboard, and saves `best_model.pkl`. |
| `GET` | `/api/evaluation` | Returns champion model performance report & metrics leaderboard. |
| `POST` | `/api/predict` | Runs inference using `best_model.pkl` on an uploaded test CSV file. |
| `POST` | `/api/predict-row` | Runs inference on a single JSON feature payload. |

---

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
