import pandas as pd
import numpy as np
from scipy.signal import argrelextrema
from datetime import datetime, timedelta
import yfinance as yf

def detect_multi_bottoms(df, window=5, tolerance=0.02):
    """
    Detect double and triple bottom patterns in stock data
    
    Args:
        df: DataFrame with columns ['Date', 'Open', 'High', 'Low', 'Close']
        window: Period for local minima detection
        tolerance: Price tolerance for bottom matching (2% default)
    
    Returns:
        dict: Contains detected patterns with dates and prices
    """
    # Find local minima
    lows = df['Low'].values
    minima_idx = argrelextrema(lows, np.less, order=window)[0]
    
    if len(minima_idx) < 2:
        return {'double_bottoms': [], 'triple_bottoms': []}
    
    minima_prices = lows[minima_idx]
    minima_dates = df.iloc[minima_idx]['Date'].values
    
    double_bottoms = []
    triple_bottoms = []
    
    # Check for double bottoms
    for i in range(len(minima_idx) - 1):
        for j in range(i + 1, len(minima_idx)):
            price1, price2 = minima_prices[i], minima_prices[j]
            
            # Check if prices are similar within tolerance
            if abs(price1 - price2) / min(price1, price2) <= tolerance:
                # Ensure there's a peak between bottoms
                between_high = df.iloc[minima_idx[i]:minima_idx[j]]['High'].max()
                if between_high > max(price1, price2) * 1.05:  # 5% higher than bottoms
                    double_bottoms.append({
                        'bottom1_date': minima_dates[i],
                        'bottom1_price': price1,
                        'bottom2_date': minima_dates[j],
                        'bottom2_price': price2,
                        'peak_between': between_high
                    })
    
    # Check for triple bottoms
    for i in range(len(minima_idx) - 2):
        for j in range(i + 1, len(minima_idx) - 1):
            for k in range(j + 1, len(minima_idx)):
                price1, price2, price3 = minima_prices[i], minima_prices[j], minima_prices[k]
                
                # Check if all three prices are similar
                avg_price = (price1 + price2 + price3) / 3
                if all(abs(p - avg_price) / avg_price <= tolerance for p in [price1, price2, price3]):
                    # Check for peaks between bottoms
                    peak1 = df.iloc[minima_idx[i]:minima_idx[j]]['High'].max()
                    peak2 = df.iloc[minima_idx[j]:minima_idx[k]]['High'].max()
                    
                    if peak1 > avg_price * 1.05 and peak2 > avg_price * 1.05:
                        triple_bottoms.append({
                            'bottom1_date': minima_dates[i],
                            'bottom1_price': price1,
                            'bottom2_date': minima_dates[j],
                            'bottom2_price': price2,
                            'bottom3_date': minima_dates[k],
                            'bottom3_price': price3,
                            'peak1': peak1,
                            'peak2': peak2
                        })
    
    return {'double_bottoms': double_bottoms, 'triple_bottoms': triple_bottoms}

def fetch_nse_data(symbol, days=90):
    """Fetch real NSE stock data for past 3 months"""
    end_date = datetime.now()
    start_date = end_date - timedelta(days=days)
    
    # Add .NS suffix for NSE stocks
    if not symbol.endswith('.NS'):
        symbol = symbol + '.NS'
    
    try:
        ticker = yf.Ticker(symbol)
        data = ticker.history(start=start_date, end=end_date)
        
        if data.empty:
            raise ValueError(f"No data found for symbol {symbol}")
        
        # Reset index to get Date as column
        data = data.reset_index()
        data = data[['Date', 'Open', 'High', 'Low', 'Close']]
        
        return data
    
    except Exception as e:
        print(f"Error fetching data for {symbol}: {e}")
        return None

def filter_last_3_months(df):
    """Filter data for last 3 months"""
    three_months_ago = datetime.now() - timedelta(days=90)
    return df[df['Date'] >= three_months_ago]

def analyze_nse_stocks(symbols):
    """Analyze multiple NSE stocks for multi-bottom patterns"""
    for symbol in symbols:
        print(f"\n{'='*60}")
        print(f"ANALYZING: {symbol}")
        print(f"{'='*60}")
        
        # Fetch real NSE data
        df = fetch_nse_data(symbol)
        
        if df is None:
            print(f"Skipping {symbol} - data fetch failed")
            continue
        
        # Filter for last 3 months
        df = filter_last_3_months(df)
        
        if len(df) < 30:  # Need minimum data points
            print(f"Insufficient data for {symbol} - only {len(df)} days")
            continue
        
        print(f"Analyzing {len(df)} days of data from {df['Date'].min().date()} to {df['Date'].max().date()}")
        print(f"Price range: ₹{df['Low'].min():.2f} - ₹{df['High'].max():.2f}")
        
        # Detect patterns
        patterns = detect_multi_bottoms(df)
        
        # Display results
        print("\n=== DOUBLE BOTTOMS ===")
        if patterns['double_bottoms']:
            for i, pattern in enumerate(patterns['double_bottoms'], 1):
                print(f"Pattern {i}:")
                print(f"  Bottom 1: {str(pattern['bottom1_date'])[:10]} @ ₹{pattern['bottom1_price']:.2f}")
                print(f"  Bottom 2: {str(pattern['bottom2_date'])[:10]} @ ₹{pattern['bottom2_price']:.2f}")
                print(f"  Peak between: ₹{pattern['peak_between']:.2f}")
                print("-" * 40)
        else:
            print("No double bottom patterns found")
        
        print("\n=== TRIPLE BOTTOMS ===")
        if patterns['triple_bottoms']:
            for i, pattern in enumerate(patterns['triple_bottoms'], 1):
                print(f"Pattern {i}:")
                print(f"  Bottom 1: {str(pattern['bottom1_date'])[:10]} @ ₹{pattern['bottom1_price']:.2f}")
                print(f"  Bottom 2: {str(pattern['bottom2_date'])[:10]} @ ₹{pattern['bottom2_price']:.2f}")
                print(f"  Bottom 3: {str(pattern['bottom3_date'])[:10]} @ ₹{pattern['bottom3_price']:.2f}")
                print("-" * 40)
        else:
            print("No triple bottom patterns found")
        
        # Save data for reference
        df.to_csv(f'{symbol}_data.csv', index=False)

def main():
    # Popular NSE stocks to analyze
    nse_symbols = [
        'RELIANCE',    # Reliance Industries
        'TCS',         # Tata Consultancy Services
        'INFY',        # Infosys
        'HDFCBANK',    # HDFC Bank
        'ICICIBANK',   # ICICI Bank
        'SBIN',        # State Bank of India
        'BHARTIARTL',  # Bharti Airtel
        'ITC',         # ITC Limited
        'HINDUNILVR',  # Hindustan Unilever
        'LT'           # Larsen & Toubro
    ]
    
    print("Fetching real NSE data for multi-bottom pattern analysis...")
    print(f"Analyzing {len(nse_symbols)} stocks for past 3 months")
    
    analyze_nse_stocks(nse_symbols)

if __name__ == "__main__":
    main()