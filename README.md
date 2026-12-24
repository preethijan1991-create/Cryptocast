# CryptoCast: Multi-Horizon Bitcoin Price Forecasting Using Deep Learning

## Project Overview
CryptoCast is a deep learning project for forecasting Bitcoin closing prices from historical market data. It uses the previous 60 days of observations to predict prices for the next 1, 3, or 7 days, and compares CNN, RNN, LSTM, and Transformer architectures.

> **Note:** Forecasts are experimental estimates, not financial advice. Cryptocurrency markets are volatile, and past performance does not guarantee future results.

## Problem Statement
Bitcoin prices exhibit volatility and complex time-dependent patterns. This project explores whether deep learning architectures can learn from historical price sequences to produce useful short-term, multi-step forecasts.

## Objectives
- Prepare and explore historical Bitcoin data.
- Build 60-day sliding-window input sequences.
- Forecast the next 1, 3, and 7 daily closing prices.
- Train and compare 1D-CNN, Simple RNN, LSTM, and Transformer models.
- Evaluate predictions with MAE, RMSE, and MAPE.
- Visualize training loss, actual versus predicted prices, error distributions, and horizon-wise results.

## Domain and Skills
**Domain:** Financial Analytics, Cryptocurrency, Deep Learning

**Skills:** Time Series Analysis, Sequence Modeling, Deep Learning Forecasting, Multi-Step Prediction, Model Comparison, Regression Evaluation, and ML System Design.

## Dataset
The dataset contains the following fields:

| Column | Description |
| --- | --- |
| `Date` | Trading date |
| `Price` | Closing price and prediction target |
| `Open` | Opening price |
| `High` | Highest price of the day |
| `Low` | Lowest price of the day |
| `Vol.` | Trading volume |
| `Change %` | Daily percentage change |

**Dataset link:** [Bitcoin dataset (Google Sheets)](https://docs.google.com/spreadsheets/d/1Z3-mdxnykuWPk43qWYFTdh6wgG-OuEaGno7AwAcFUN8/edit?usp=sharing)

## Methodology
1. **Data cleaning:** Parse dates and numeric fields, handle missing values, and sort records in ascending date order.
2. **Feature selection:** Use `Price` as the required feature; optionally add `Open`, `High`, `Low`, `Vol.`, and `Change %`.
3. **Chronological splitting:** Split data into training, validation, and test periods without shuffling. Fit scalers on training data only to prevent leakage.
4. **Scaling:** Normalize numeric features using `MinMaxScaler` fitted to training observations.
5. **Sliding windows:** Use the past 60 daily observations as input; use the next 1, 3, or 7 closing prices as targets. Ensure windows do not cross evaluation boundaries in ways that leak future targets.
6. **Training:** Train and tune models on training and validation periods using fixed random seeds.
7. **Evaluation:** Inverse-transform predicted prices and compute metrics on the held-out test period.

## Forecast Horizons
| Horizon | Input | Output |
| --- | --- | --- |
| 1D | Past 60 days | Next 1 daily closing price |
| 3D | Past 60 days | Next 3 daily closing prices |
| 7D | Past 60 days | Next 7 daily closing prices |

## Deep Learning Models
| Model | Main strength |
| --- | --- |
| 1D-CNN | Detects local temporal patterns |
| Simple RNN | Learns sequential dependencies |
| LSTM | Captures longer-range dependencies |
| Transformer | Uses self-attention to model context across the input sequence |

Models can be trained separately for each horizon or configured with a multi-output prediction head.

## Evaluation
- **MAE:** Average absolute difference between actual and predicted prices.
- **RMSE:** Square root of average squared error; penalizes larger errors more heavily.
- **MAPE:** Average absolute percentage error; use caution when actual values are near zero.

Compare each model **separately at 1D, 3D, and 7D horizons**. Lower errors indicate better performance on the evaluated test data; no architecture is guaranteed to be best.

### Results Template
Fill in this table after running evaluation. Do not treat blank cells as measured results.

| Model | Horizon | MAE | RMSE | MAPE (%) |
| --- | --- | --- | --- | --- |
| 1D-CNN | 1D / 3D / 7D | TBD | TBD | TBD |
| RNN | 1D / 3D / 7D | TBD | TBD | TBD |
| LSTM | 1D / 3D / 7D | TBD | TBD | TBD |
| Transformer | 1D / 3D / 7D | TBD | TBD | TBD |

## Visualizations
- Training and validation loss curves
- Actual versus predicted Bitcoin closing prices
- Prediction error distributions
- Comparison of models across forecast horizons

## Technology Stack
Python, Pandas, NumPy, scikit-learn, Matplotlib, and TensorFlow/Keras or PyTorch. A Streamlit interface may be added for interactive forecasting.