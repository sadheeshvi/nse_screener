import yfinance as yf
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import argrelextrema
from tqdm import tqdm
from niftystocks import ns as nis
from nsetools import Nse

# Define Fibonacci ratios for harmonic patterns
FIB_RETRACEMENTS = {
    "Gartley": (0.618, 0.786, 1.272, 1.618),
    "Bat": (0.382, 0.886, 2.618, 3.618),
    "Butterfly": (0.786, 0.886, 1.618, 2.618),
    "Crab": (0.382, 0.618, 2.618, 3.618),
}
#  FIB_RETRACEMENTS = {
#     "Gartley": (0.618, 0.786, 1.272, 1.414, 1.618),  # Added 1.414 for potential reversal
#     "Bat": (0.382, 0.886, 1.130, 2.618, 3.618),  # Added 1.130 as a strong reversal level
#     "Butterfly": (0.786, 0.886, 1.272, 1.618, 2.618),  # Added 1.272 for early reversal
#     "Crab": (0.382, 0.618, 1.618, 2.618, 3.618),  # Added 1.618 as potential reversal point
# }


def fetch_stock_data(symbol, period="6mo", interval="1d"):
    """Fetch NSE stock data using yfinance."""
    stock = yf.Ticker(symbol)
    data = stock.history(period=period, interval=interval)
    return data


def detect_harmonic_patterns(prices):
    """Identify potential harmonic patterns using Fibonacci ratios."""
    patterns = []

    # Find local extrema (highs and lows)
    min_indices = argrelextrema(prices.values, np.less, order=5)[0]
    max_indices = argrelextrema(prices.values, np.greater, order=5)[0]

    extrema = sorted(np.concatenate((min_indices, max_indices)))
    if len(extrema) < 4:
        return None  # Not enough points for a pattern

    # Check Fibonacci retracements for harmonic patterns
    for i in range(len(extrema) - 3):
        X, A, B, C = extrema[i: i + 4]
        XA = abs(prices.iloc[X] - prices.iloc[A])
        AB = abs(prices.iloc[A] - prices.iloc[B])
        BC = abs(prices.iloc[B] - prices.iloc[C])
        CD = abs(prices.iloc[C] - prices.iloc[-1])  # Last point as D

        for pattern, (XA_ret, AB_ret, BC_ext, CD_ext) in FIB_RETRACEMENTS.items():
            if (XA_ret * XA <= AB <= 0.886 * XA) and (BC_ext * BC <= CD <= CD_ext * BC):
                patterns.append((pattern, X, A, B, C, len(prices) - 1))

    return patterns


def plot_patterns(data, patterns, symbol):
    """Plot stock data and detected harmonic patterns."""
    plt.figure(figsize=(12, 6))
    plt.plot(data.index, data["Close"], label="Stock Price", color="blue")

    for pattern, X, A, B, C, D in patterns:
        points = [X, A, B, C, D]
        plt.plot(
            data.index[points],
            data["Close"].iloc[points],
            marker="o",
            label=f"{pattern} Pattern",
        )

    plt.legend()
    plt.title(f"Harmonic Patterns in {symbol}")
    plt.xlabel("Date")
    plt.ylabel("Price")
    plt.grid()
    # plt.show()


# Run the analysis
# symbol = "TCS"  # Example NSE stock
# csv_file_path = "/home/sadheesh/codebase/pocs/stock_filter/ind_nifty500list.csv"
# csv_file_path = "/home/sadheesh/codebase/pocs/stock_filter/nifty_full_list.csv"

# Load data into pandas DataFrame
# nifty_500_df = pd.read_csv(csv_file_path)
# tickers = nifty_500_df["Symbol"].tolist()
# tickers = nis.get_nifty500_with_ns()
nse = Nse()
symbols = nse.get_stock_codes()
tickers = [s_symbol + ".NS" for s_symbol in symbols]

final_dict ={}
print(len(tickers))
for symbol in tqdm(tickers, desc="Processing Stocks", unit="stock"):
    data = fetch_stock_data(symbol)
    patterns = detect_harmonic_patterns(data["Close"])

    if patterns:
        final_dict[symbol] = patterns
        # print(f"Detected Harmonic Patterns in {symbol}: {patterns}")
        plot_patterns(data, patterns, symbol)
    else:
        # print(f"No harmonic patterns detected in {symbol}.")
        pass
print("final_dict is ",final_dict)
def get_pe_ratio(ticker_symbol):
    stock = yf.Ticker(ticker_symbol)
    pe_ratio = stock.info.get('trailingPE')  # Fetch trailing PE ratio
    return pe_ratio

longest_key = max(final_dict, key=lambda k: len(final_dict[k]))
print(longest_key)
for key in sorted(final_dict.keys(), key=lambda k: len(final_dict[k]), reverse=True):
    print(key, len(final_dict[key]), "PE values is - ", get_pe_ratio(key))