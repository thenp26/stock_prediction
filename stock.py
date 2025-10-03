import yfinance as yf
import pandas
import matplotlib.pyplot as plt

from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
ticker_symbol = 'TSLA'
start_date = '2020-01-01'
end_date = '2024-12-31'

stock_data = yf.download(ticker_symbol, start=start_date, end=end_date)
# print("--- First 5 Rows ---")
# print(stock_data.head())
# print("\n--- Last 5 Rows ---")
# print(stock_data.tail())
#
#
#
# plt.figure(figsize=(15, 7))
#
# stock_data['Close'].plot()
# plt.title('TSLA Close Price History (2020-2024)')
# plt.xlabel('Date')
# plt.ylabel('Close Price USD ($)')
# plt.grid(True)
# plt.show()

# # Create a 50-day moving average of the Close price
stock_data['MA50'] = stock_data['Close'].rolling(window=50).mean()
#
# # Display the new column in the last 5 rows (the first 49 rows of MA50 will be empty)
# print(stock_data.tail())

# target variable
stock_data['Prediction'] = stock_data['Close'].shift(-1)
stock_data.dropna(inplace=True)
split_point = int(len(stock_data)*0.8)
X = stock_data[['Close', 'MA50']]
y = stock_data['Prediction']
#split the data
X_train = X[:split_point]
y_train = y[:split_point]
X_test = X[split_point:]
y_test = y[split_point:]

# print(f"Training set size: {len(X_train)}")
# print(f"Testing set size: {len(X_test)}")

#train the model and evaluate @thenp26
model = LinearRegression()
model.fit(X_train, y_train)


predictions = model.predict(X_test)

#model_evaluation
mse = mean_squared_error(y_test, predictions)
r2 = r2_score(y_test, predictions)

print(mse)
print(r2)

plt.figure(figsize=[8,8])
plt.plot(y_test.index, y_test, label='Actual')
plt.plot(y_test.index, predictions, label='Predicted price')
plt.title('Stock price prediction')
# save the plt
plt.savefig('my_plot.png')
plt.xlabel('Date')
plt.ylabel('Price')
plt.legend()
plt.grid(True)
plt.show()