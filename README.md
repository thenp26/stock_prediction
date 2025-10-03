# Simple Stock Price Predictor (Learning Exercise)

This project is an educational exercise to demonstrate a basic machine learning workflow for **time-series** data. The goal is to predict the next day's closing price of a stock based on its recent price history.

![Prediction Plot](stock_plot.png)

---
## Objective

The primary goal of this project was to practice:
* Fetching financial data using the `yfinance` library.
* Handling and preparing time-series data for a machine learning model.
* Performing a **chronological** train-test split, which is crucial for time-dependent data.
* Building and evaluating a baseline regression model using **Scikit-learn**.
* Visualizing the model's predictions against actual prices.

---
## Process

1.  **Data Collection:** Fetched historical stock data for Tesla (`TSLA`) from 2020 to the end of 2024 using `yfinance`.
2.  **Feature Engineering:** Created a 50-day moving average (`MA50`) of the closing price to use as a feature.
3.  **Data Preparation:** Structured the data for prediction by setting the target (`y`) as the next day's closing price.
4.  **Train-Test Split:** Split the data chronologically into an 80% training set and a 20% testing set.
5.  **Modeling:** Trained a `LinearRegression` model.
6.  **Evaluation:** The model was evaluated on the test set, achieving an R-squared score of **0.98**.

---
## Tech Stack

* Python 3
* Pandas
* NumPy
* yfinance
* Scikit-learn
* Matplotlib

---
## Limitations & Reflections

This project is intended for educational purposes only and is **not a viable trading strategy**.

The model's high R-squared score (0.98) is primarily due to the fact that the best predictor for tomorrow's stock price is often today's price. This is a common characteristic of a naive forecast.

Real-world financial forecasting is significantly more complex and would require more sophisticated features, advanced time-series models (like LSTMs), and rigorous backtesting.