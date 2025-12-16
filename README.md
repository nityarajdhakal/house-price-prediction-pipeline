# 🏡 End-to-End House Price Prediction System

### 🚀 Project Overview
This project is a production-grade Machine Learning pipeline designed to predict housing prices using the **King County House Sales dataset**. Unlike standard analysis scripts, this project focuses on **deployment readiness**, **data integrity**, and **engineering robust features**.

### ⚠️ Data Integrity & Ethics Statement
During the feature engineering phase, I identified that `Price_per_Sqft` had a near-perfect correlation with the target variable.
*   **Decision:** I **strictly excluded** this feature from the training set.
*   **Reasoning:** Including it would constitute **Target Leakage** (as price is unknown at inference time).
*   **Result:** The model's performance (R² ~0.79) is a realistic reflection of predictive power based on legitimate features like Location, Grade, and Condition.

### 📸 Live Demo
*(Run the app locally to see the interactive interface)*
![App Screenshot](app_screenshot.png)

---

## 🛠️ Key Features

### 1. Advanced Feature Engineering
I transformed raw data into meaningful signals:
*   **Luxury Score:** A weighted combination of *Construction Grade* (1-13) and *Waterfront View*.
*   **Room Density:** Ratio of total rooms to square footage to identify spaciousness.
*   **House Age:** Calculated dynamically from `YearBuilt`.
*   **Interaction Terms:** `Bedroom_Bathroom_Ratio` and `Area_per_Floor`.

### 2. Production Inference Pipeline
Instead of just running `model.predict()`, I implemented a robust `predict_house_price()` wrapper function that:
*   Accepts raw user inputs (e.g., "Suburban", "Excellent").
*   Applies saved Label Encoders and Scalers.
*   Handles missing or unseen categories gracefully.
*   Returns a prediction with a 95% confidence interval.

### 3. MLOps Architecture
The project saves all necessary artifacts for deployment:
*   `best_house_price_model.pkl` (Trained Random Forest)
*   `feature_scaler.pkl` (StandardScaler)
*   `label_encoders.pkl` (Categorical Mappers)
*   `feature_names.pkl` (Column ordering enforcement)

---

## 📊 Model Performance

After hyperparameter tuning using **GridSearchCV**, the **Random Forest Regressor** outperformed Linear Regression significantly.

| Metric | Score | Interpretation |
| :--- | :--- | :--- |
| **R² Score** | **0.7923** | Captures ~79% of price variance (High for real-world data) |
| **RMSE** | **$105k** | Average error magnitude |
| **Bias** | **~$1,000** | Near-zero mean residual indicates an **unbiased model** |

**Top 3 Drivers of Price:**
1.  **Construction Grade** (Quality)
2.  **Location** (Zipcode/Neighborhood)
3.  **Living Area** (SqFt)

---

## 💻 How to Run

### 1. Prerequisites
Ensure you have Python installed. Install dependencies:
```bash
pip install -r requirements.txt

---



