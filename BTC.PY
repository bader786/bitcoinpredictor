import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import numpy as np
import sys
import requests
import mplfinance as mpf
from pandas.plotting import scatter_matrix


trading = pd.read_csv("BTC_data_5years_cleaned.csv")


trading.hist(bins=50, figsize=(20,15))
plt.show(block=False)
plt.pause(2)  
plt.close()

train_set, test_set = train_test_split(trading, test_size=0.2, random_state=42)
print(f"Training set size: {len(train_set)}")
print(f"Test set size: {len(test_set)}")


trading_numeric = trading.select_dtypes(include=["number"])
corr_matrix = trading_numeric.corr()
print("Correlation with Low:")
print(corr_matrix["Low"].sort_values(ascending=False))


scatter_matrix(trading[["Low", "High", "Open", "Close", "Volume"]], figsize=(12,8))
plt.show(block=False)
plt.pause(2)  
plt.close()


trading['Close_next'] = trading['Close'].shift(-1)
trading = trading[:-1]
trading['Close_mean_3'] = trading['Close'].rolling(window=3).mean().shift(1)
trading['Volume_mean_3'] = trading['Volume'].rolling(window=3).mean().shift(1)
trading = trading.dropna()


features = ["Open", "High", "Low", "Volume", "Close_mean_3", "Volume_mean_3"]
X = trading[features]
y = trading['Close_next']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)


model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)


print("\n=== MODEL EVALUATION ===")
print("Mean Absolute Error:", mean_absolute_error(y_test, y_pred))
print("Mean Squared Error:", mean_squared_error(y_test, y_pred))
print("R^2 Score:", r2_score(y_test, y_pred))


def get_current_btc_price():
    url = "https://api.coingecko.com/api/v3/simple/price?ids=bitcoin&vs_currencies=inr"
    resp = requests.get(url)
    price = resp.json()['bitcoin']['inr']
    return price


def plot_candlestick(df, n_days=20):
    df_candle = df[-n_days:][['Date','Open','High','Low','Close']].copy()
    df_candle['Date'] = pd.to_datetime(df_candle['Date'])
    df_candle.set_index('Date', inplace=True)
    mpf.plot(df_candle, type='candle', style='charles', title=f"Last {n_days} Days - BTC-INR")


def get_next_ml_prediction():
    last_row = trading.iloc[-1]
    last_features = last_row[features].values.reshape(1, -1)
    pred_close = model.predict(last_features)[0]
    latest_close = last_row["Close"]
    action = "HOLD or BUY" if pred_close > latest_close else "SELL"
    return pred_close, action


def chatbot():
    print("\n" + "="*50)
    print("ahmed BTC Predictor: Hi! I am your long-term Bitcoin prediction bot.")
    print("You can ask about ML model predictions, real-time BTC price, dataset stats, or even other data points.")
    print("Type 'candlestick' to see last 20 days chart, 'predict' for ML prediction, 'live' for live price, or 'exit' to leave.")
    print("="*50)
    
    while True:
        user_input = input("\nYou: ").strip().lower()
        if user_input == "exit":
            print("ahmed: Thank you! I am best for long-term BTC prediction using your ML model prediction.")
            sys.exit()
        elif "predict" in user_input:
            pred_price, advice = get_next_ml_prediction()
            print(f"ahmed: ML model long-term predicted next closing price: ₹{pred_price:,.2f}")
            print(f"ahmed: Advice: {advice}")
            print("ahmed: All my answers are focused on long-term prediction!")
        elif "live" in user_input:
            try:
                price = get_current_btc_price()
                print(f"ahmed: Current live BTC price (from CoinGecko): ₹{price:,.2f}")
            except Exception as e:
                print(f"ahmed: Sorry, couldn't fetch live price. {e}")
        elif "candlestick" in user_input or "trend" in user_input:
            try:
                plot_candlestick(trading)
                print("ahmed: Here are the last 20 days candlestick trends for BTC-INR!")
            except Exception as e:
                print(f"ahmed: Sorry, couldn't plot candlesticks. {e}")
        elif "average" in user_input or "mean" in user_input:
            avg = trading["Close"].mean()
            print(f"ahmed: The mean closing price in your dataset is ₹{avg:,.2f}")
        elif "highest" in user_input or "max" in user_input:
            mc = trading["Close"].max()
            print(f"ahmed: The highest closing price: ₹{mc:,.2f}")
        elif "lowest" in user_input or "min" in user_input:
            mn = trading["Close"].min()
            print(f"ahmed: The lowest closing price: ₹{mn:,.2f}")
        else:
            print("ahmed: Try asking for 'predict', 'live', 'candlestick', 'average', 'max', or 'min'.")


if __name__ == "__main__":
    chatbot()