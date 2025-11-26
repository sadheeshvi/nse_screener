import yfinance as yf
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import argrelextrema
from tqdm import tqdm
from niftystocks import ns as nis
import ta
from tqdm import tqdm
from nsetools import Nse


# below line will fetch nifty 500 stocks realtime
# tickers = nis.get_nifty500_with_ns()
nse = Nse()
symbols = nse.get_stock_codes()
ticker = [s_symbol + ".NS" for s_symbol in symbols]
tickers = ticker[:5000]


def get_darvas_box(df, symbol, window=5):
    """
    Calculates Darvas Box high/low from previous candles.
    """
    if len(df) < window:
        return None, None

    # Define the box from previous N candles excluding the latest candle
    box_data = df.iloc[-(window+1):-1]

    box_high = box_data['High'][symbol].max()
    box_low = box_data['Low'][symbol].min()
    # print(box_high,'eeeeeeee',box_low,'rrrrrr',type(box_high),type(box_low))#,box_high[''],box_low[''])
    return box_high, box_low


breakout_stocks = []
for symbol in tqdm(tickers, desc="Processing Stocks", unit="stock"):
    try:
        df = yf.download(symbol, period='6mo', interval='4h',
                         progress=False, auto_adjust=False)
        if len(df) < 35:
            continue
        # print(df)
        # print(type(df['Close']) ,df['Close'],df['Close'].shape,type(df['High']),df['High'],df['High'].shape,type(df['Low']),df['Low'],df['Low'].shape)
        # print(type(df['Close']) ,df['Close'],df['Close'].shape)
        # Technical Indicators
        # print(df.head)
        df['rsi'] = ta.momentum.RSIIndicator(close=df['Close'][symbol]).rsi()
        # print("rsi crossed")
        df['ema_20'] = ta.trend.EMAIndicator(
            close=df['Close'][symbol], window=20).ema_indicator()
        df['ema_35'] = ta.trend.EMAIndicator(
            close=df['Close'][symbol], window=35).ema_indicator()
        df['ema_50'] = ta.trend.EMAIndicator(
            close=df['Close'][symbol], window=50).ema_indicator()
        df['ema_100'] = ta.trend.EMAIndicator(
            close=df['Close'][symbol], window=100).ema_indicator()
        df['ema_200'] = ta.trend.EMAIndicator(
            close=df['Close'][symbol], window=200).ema_indicator()

        df["SMA_20"] = ta.trend.sma_indicator(df['Close'][symbol], window=20)
        df["SMA_35"] = ta.trend.sma_indicator(df['Close'][symbol], window=35)
        df["SMA_50"] = ta.trend.sma_indicator(df['Close'][symbol], window=50)
        df["SMA_100"] = ta.trend.sma_indicator(df['Close'][symbol], window=100)
        df["SMA_200"] = ta.trend.sma_indicator(df['Close'][symbol], window=200)
        # ADX and DI
        adx = ta.trend.ADXIndicator(
            high=df['High'][symbol], low=df['Low'][symbol], close=df['Close'][symbol], window=14)
        df['cci'] = ta.trend.CCIIndicator(
            high=df['High'][symbol], low=df['Low'][symbol], close=df['Close'][symbol], window=20).cci()
        df['adx'] = adx.adx()
        df['plus_di'] = adx.adx_pos()
        df['minus_di'] = adx.adx_neg()

        # Newly added for improvement
        bb = ta.volatility.BollingerBands(close=df['Close'][symbol])
        df['bb_upper'] = bb.bollinger_hband()
        df['bb_lower'] = bb.bollinger_lband()
        macd = ta.trend.MACD(close=df['Close'][symbol])
        df['macd'] = macd.macd()
        df['macd_signal'] = macd.macd_signal()
        df['prev_high'] = df['High'][symbol].shift(1)

        # Volume SMA
        df['vol_sma_20'] = df['Volume'][symbol].rolling(window=20).mean()
        df['vol_sma_35'] = df['Volume'][symbol].rolling(window=35).mean()
        df['vol_sma_50'] = df['Volume'][symbol].rolling(window=50).mean()
        df['vol_sma_100'] = df['Volume'][symbol].rolling(window=100).mean()
        df['vol_sma_200'] = df['Volume'][symbol].rolling(window=200).mean()
        df['dar_high'], df['dar_low'] = get_darvas_box(df, symbol, window=20)
        latest = df.iloc[-1]
        # print("base_data is ")
        # Logic check
        base_data = {}
        base_data['High'] = latest['High'][symbol]
        base_data['Low'] = latest['Low'][symbol]
        base_data['Volume'] = latest['Volume'][symbol]
        base_data['vol_sma_20'] = latest['vol_sma_20']['']
        base_data['vol_sma_35'] = latest['vol_sma_35']['']
        base_data['vol_sma_50'] = latest['vol_sma_50']['']
        base_data['vol_sma_100'] = latest['vol_sma_100']['']
        base_data['vol_sma_200'] = latest['vol_sma_200']['']
        base_data['rsi'] = latest['rsi']['']
        base_data['Close'] = latest['Close'][symbol]
        base_data['Open'] = latest['Open'][symbol]
        base_data['ema_20'] = latest['ema_20']['']
        base_data['ema_35'] = latest['ema_35']['']
        base_data['adx'] = latest['adx']['']
        base_data['plus_di'] = latest['plus_di']['']
        base_data['minus_di'] = latest['minus_di']['']
        base_data['bb_upper'] = latest['bb_upper']['']
        base_data['bb_lower'] = latest['bb_lower']['']
        base_data['macd'] = latest['macd']['']
        base_data['macd_signal'] = latest['macd_signal']['']
        base_data['prev_high'] = latest['prev_high']['']
        base_data['darvas_high'] = latest['dar_high']['']
        base_data['darvas_low'] = latest['dar_low']['']
        base_data['cci'] = latest['cci']['']
        base_data['SMA_20'] = latest['SMA_20']['']
        base_data['SMA_35'] = latest['SMA_35']['']
        base_data['SMA_50'] = latest['SMA_50']['']
        base_data['SMA_100'] = latest['SMA_100']['']
        base_data['SMA_200'] = latest['SMA_200']['']
        # base_data['supertrend'] = supertrend.super_trend()
        # base_data['supertrend_direction'] = supertrend.super_trend_direction()
        # print(base_data)
        # if (
        #     base_data['Volume'] > 3 * base_data['vol_sma_50']
        #     and 50 < base_data['rsi'] < 70
        #     and base_data['Close'] > base_data['ema_20']
        #     and base_data['Close'] > base_data['ema_35']
        #     #and base_data['Close'] > base_data['Open']
        #     and base_data['adx'] > 20
        #     and base_data['plus_di'] > base_data['minus_di']
        # ):
        # if (
        #     base_data['Volume'] > 1.5 * base_data['vol_sma_50']
        #     and 50 < base_data['rsi'] < 70
        #     and base_data['Close'] > base_data['ema_20']
        #     and base_data['Close'] > base_data['ema_35']
        #     and base_data['adx'] > 20
        #     and base_data['plus_di'] > base_data['minus_di']
        #     and base_data['macd'] > base_data['macd_signal']
        #     # and base_data['Close'] > base_data['bb_upper']
        #     and base_data['Close'] > base_data['prev_high']
        #     and base_data['Close'] > base_data['darvas_high']
        #     # optional: and base_data['supertrend_direction'] == 1
        # ):
        # print(f"base data for {symbol} is ## ", base_data)
        # filter condition
        #   1) Close Price is above all SMA  **AND
        #   2) Open price is less than ANY ONE of  SMA ** AND
        #   3) Close id greater than open - green candle ** AND
        #   4) All SMA's giving way to younger generation 
        if (

            # 50 < base_data['rsi'] < 70
            # (base_data['Close'] > base_data['SMA_20']
            #  and base_data['Close'] > base_data['SMA_35']
            #  and base_data['Close'] > base_data['SMA_50']
            #  and base_data['Close'] > base_data['SMA_100']
            #  and base_data['Close'] > base_data['SMA_200']) and
            # (base_data['Open'] < base_data['SMA_20']
            #  or base_data['Open'] < base_data['SMA_35']
            #  or base_data['Open'] < base_data['SMA_50']
            #  or base_data['Open'] < base_data['SMA_100']
            #  or base_data['Open'] < base_data['SMA_200']) and
            # (base_data['Close'] > base_data['Open']) and
            base_data['Volume'] > 1.3 * base_data['vol_sma_50'] and
            # (base_data['SMA_20'] > base_data['SMA_35'] > base_data['SMA_50']
            #  > base_data['SMA_100'] > base_data['SMA_200'])
            ((base_data['SMA_20'] > base_data['SMA_50']) and (base_data['SMA_100'] < base_data['SMA_200']))
            and base_data['adx'] > 20
            and base_data['plus_di'] > base_data['minus_di']
            # and base_data['macd'] > base_data['macd_signal']
            # and base_data['Close'] > base_data['bb_upper']
            # and base_data['Close'] > base_data['prev_high']
            # and base_data['Close'] > base_data['darvas_high']
            # optional: and base_data['supertrend_direction'] == 1
        ):
            # print(symbol, base_data['macd'],  base_data['vol_sma_20'], base_data['vol_sma_35'], base_data['vol_sma_50'],  base_data['vol_sma_100'], base_data['vol_sma_200'],
            #      base_data['macd_signal'], base_data['bb_upper'], base_data['prev_high'], base_data['darvas_high'], base_data['Close'])
            print(f"base data for {symbol} is ## ", base_data)
            breakout_stocks.append(symbol)

    except Exception as e:
        print(f"Error processing {symbol}: {e}")

# Result
print("Potential SMA based breakout stocks:")


for s in breakout_stocks:
    print(s)
