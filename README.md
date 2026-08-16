# Data Science and Analytics: Time Series Analysis of Monthly Champagne Sales

> **Note:** This project was developed as a final project for the **Data Science and Analytics** course.

## Files
- `models.ipynb` — Full analysis and modeling notebook
- `selected_dataset.csv` — Raw dataset

## Tools Used
`pandas`, `numpy`, `matplotlib` (visualizations), `scipy` (statistics), `statsmodels` (seasonal_decompose, adfuller), `pmdarima` (auto_arima), `scikit-learn` (LinearRegression, evaluation metrics).

## 1. Introduction

### 1.1 Problem Statement
The objective of this project is to forecast monthly champagne sales using historical time series data spanning 1964 to 1972. By applying classical statistical models — specifically Auto ARIMA (SARIMA) and Fourier Series regression — the project aims to identify underlying trends and seasonality patterns, and to evaluate which model provides more accurate out-of-sample forecasts for business planning purposes.

Accurately forecasting champagne sales is commercially significant: the beverage industry relies on precise demand forecasts to manage inventory, logistics, and marketing budgets — especially around peak holiday periods where demand can spike 4-5x above average.

### 1.2 Dataset Overview
- **Dataset Name:** Monthly Champagne Sales
- **Source:** Jason Brownlee / Machine Learning Mastery GitHub Datasets
- **Time Range:** January 1964 – September 1972
- **Frequency:** Monthly
- **Observations:** 105 data points
- **Target Variable:** "Sales" — monthly champagne sales (units)
- **Features:** Single univariate series (Month + Sales)

The dataset exhibits two key characteristics:
1. A clear **upward trend** - sales roughly tripled from 1964 to 1972.
2. Strong **annual seasonality** - sales peak every December (holiday season) and trough every August.

---

## 2. Data Collection & Preprocessing

### 2.1 Data Cleaning
The dataset contains zero missing values and zero duplicate records. While standard statistical methods might flag the extreme sales values in December as "outliers", these are not errors or anomalies. They represent the natural, expected seasonal peaks of champagne sales during the holiday season. Therefore, no outlier trimming, capping, or imputation was applied.

### 2.2 Feature Engineering
Two engineered features were added:
- **Z-Score Normalization:** computed during EDA to support outlier/distribution inspection; not used as a model input.
- **Numeric time index:** Required for the regression-based Fourier model.

### 2.3 Data Splitting
An **84/21 train-test split** was applied:
- **Train (84 samples):** Jan 1964 → Dec 1970
- **Test (21 samples):** Jan 1971 → Sep 1972

---

## 3. Exploratory Data Analysis (EDA)

### 3.1 Descriptive Statistics
- **Mean:** 4,761.15
- **Median:** 4,217.00
- **Std Dev:** 2,553.50
- **Skewness:** 1.6390 (Positive skewness indicates the distribution is right-tailed, driven by extreme December holiday peaks).

### 3.2 Time Series Decomposition
An additive decomposition (`Sales = Trend + Seasonality + Residual`) revealed:
- **Trend:** Consistent upward growth from ~2,800 (1964) to ~9,000+ units (1972).
- **Seasonality:** Highly regular 12-month cycle. December peaks are 2-3x the annual mean.
- **Residuals:** Small and approximately random.

### 3.3 Stationarity Test (ADF)
The Augmented Dickey-Fuller (ADF) test yielded a p-value of 0.3639 (> 0.05). This confirms the series is **NOT stationary**, meaning first-order differencing (d=1) is required for ARIMA modeling.

---

## 4. Modeling

### 4.1 Model 1: Auto ARIMA (SARIMA)
The `pmdarima` library's `auto_arima` function was used to automatically discover optimal hyperparameters. The algorithm selected a **SARIMA(0, 1, 1)(0, 1, 0)[12]** model. The model successfully captures both the first-order differencing and the 12-month seasonal pattern.

### 4.2 Model 2: Fourier Series (Regression-Based)
The Fourier Series model uses **sine and cosine waves** to model periodic (seasonal) behavior, combined with a linear trend term via Linear Regression.
- The `Time` variable captures the linear upward trend.
- The `sin_time` and `cos_time` variables capture the 12-month seasonal cycle.

---

## 5. Model Evaluation & Comparison

| Model | RMSE | MAPE (%) | R² |
| :--- | :--- | :--- | :--- |
| **Auto ARIMA (SARIMA)** | 1474.84 | 29.10% | 0.6213 |
| **Fourier Series** | 2410.07 | 57.96% | -0.0113 |

### Discussion
The **Auto ARIMA model outperformed the Fourier Series** on all three metrics.
- The Auto ARIMA model's advantage stems from its explicit seasonal differencing `(0,1,0)[12]`, which perfectly captures the December peaks.
- The Fourier R² is negative because the test period contains an accelerating upward trend that its linear backbone couldn't fully capture. The Fourier model only uses a simple linear trend backbone, systematically failing to keep up with the exponential growth.

---

## 6. Conclusion & Recommendations

### 6.1 Key Findings
1. **Strong upward trend:** Monthly champagne sales grew approximately 3× between 1964 and 1972.
2. **Dominant seasonality:** A highly regular 12-month seasonal cycle was confirmed.
3. **Non-stationarity:** The raw series required first-order differencing.
4. **Auto ARIMA beats Fourier:** Auto ARIMA correctly applies seasonal differencing, achieving massive error reduction.

### 6.2 Business & Research Implications
- **Inventory management:** Businesses can use the seasonal pattern to pre-stock inventory in Q4, with a 4-5x demand multiplier vs. August lows.
- **Marketing budget allocation:** Advertising spend should be front-loaded before November to capture the decision-making window for holiday purchases.
- **Revenue forecasting:** The trend component indicates consistent year-over-year growth, supporting multi-year investment planning.

### 6.3 Future Work
- **SARIMAX with Fourier:** Combine both approaches by passing Fourier features as exogenous variables to `auto_arima`.
- **Polynomial Fourier Features:** Extend with higher-frequency harmonics.
- **Holt-Winters Exponential Smoothing:** Multiplicative version handles exponential growth and seasonality natively.
- **External regressors:** Include GDP growth, wine export data, or holiday indicators as exogenous variables.
