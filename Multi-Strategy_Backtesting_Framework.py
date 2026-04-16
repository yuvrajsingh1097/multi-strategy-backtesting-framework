#!/usr/bin/env python3


"""

import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import ta
import os
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

print("🚀 Multi-Strategy Backtesting Framework")
print("=" * 60)

# =============================================================================
# CONFIGURATION - EASY TO CHANGE!
# =============================================================================
SYMBOL = 'AAPL'           # Change: TSLA, NVDA, MSFT, BTC-USD
PERIOD = '2y'             # 6mo, 1y, 2y, 5y
INITIAL_CAPITAL = 10000
COMMISSION = 0.001        # 0.1%
# =============================================================================

class TradingStrategy:
    """Base class for trading strategies"""
    def __init__(self, name):
        self.name = name
        self.signals = None
    
    def generate_signals(self, data):
        raise NotImplementedError()
    
    def get_positions(self, data):
        if self.signals is None:
            self.generate_signals(data)
        positions = self.signals.copy()
        positions = positions.fillna(method='ffill').fillna(0)
        return positions.astype(int)

class SMACrossover(TradingStrategy):
    def __init__(self, fast=20, slow=50):
        super().__init__("SMA Crossover")
        self.fast = fast
        self.slow = slow
    
    def generate_signals(self, data):
        data['SMA_fast'] = data['Close'].rolling(self.fast).mean()
        data['SMA_slow'] = data['Close'].rolling(self.slow).mean()
        self.signals = pd.Series(0, index=data.index)
        self.signals[data['SMA_fast'] > data['SMA_slow']] = 1
        self.signals[data['SMA_fast'] < data['SMA_slow']] = -1

class RSIMeanReversion(TradingStrategy):
    def __init__(self, period=14, low=30, high=70):
        super().__init__("RSI")
        self.period = period
        self.low = low
        self.high = high
    
    def generate_signals(self, data):
        data['RSI'] = ta.momentum.RSIIndicator(data['Close'], self.period).rsi()
        self.signals = pd.Series(0, index=data.index)
        self.signals[data['RSI'] < self.low] = 1
        self.signals[data['RSI'] > self.high] = -1

class BollingerBands(TradingStrategy):
    def __init__(self, period=20, std=2):
        super().__init__("Bollinger Bands")
        self.period = period
        self.std = std
    
    def generate_signals(self, data):
        bb = ta.volatility.BollingerBands(data['Close'], self.period, self.std)
        data['BB_upper'] = bb.bollinger_hband()
        data['BB_lower'] = bb.bollinger_lband()
        self.signals = pd.Series(0, index=data.index)
        self.signals[data['Close'] < data['BB_lower']] = 1
        self.signals[data['Close'] > data['BB_upper']] = -1

# Create strategies
STRATEGIES = {
    'SMA': SMACrossover(20, 50),
    'RSI': RSIMeanReversion(14, 30, 70),
    'BB': BollingerBands(20, 2)
}

class Backtester:
    def __init__(self, initial_capital=INITIAL_CAPITAL, commission=COMMISSION):
        self.initial_capital = initial_capital
        self.commission = commission
        self.data = None
        self.results = {}
    
    def fetch_data(self):
        """Download stock data"""
        print(f"📥 Downloading {SYMBOL} ({PERIOD})...")
        ticker = yf.Ticker(SYMBOL)
        self.data = ticker.history(period=PERIOD)
        
        if self.data.empty:
            raise ValueError(f"No data for {SYMBOL}")
        
        print(f"✅ {len(self.data)} days: {self.data.index[0].date()} → {self.data.index[-1].date()}")
        return self.data
    
    def run_strategy(self, strategy):
        """Run one strategy"""
        print(f"🔄 Testing {strategy.name}...")
        
        # Generate signals
        positions = strategy.get_positions(self.data)
        
        # Calculate returns
        self.data['market_returns'] = self.data['Close'].pct_change()
        strategy_returns = positions.shift(1) * self.data['market_returns']
        
        # Commissions
        trades = positions.diff().abs()
        commissions = trades * self.commission * self.data['Close']
        strategy_returns -= commissions
        
        # Equity curve
        equity = self.initial_capital * (1 + strategy_returns).cumprod()
        self.data[f'{strategy.name}_equity'] = equity
        
        # Store results
        self.results[strategy.name] = {
            'returns': strategy_returns,
            'equity': equity,
            'positions': positions,
            'metrics': self._get_metrics(strategy_returns)
        }
    
    def run_all(self):
        """Run all strategies + benchmark"""
        for name, strategy in STRATEGIES.items():
            self.run_strategy(strategy)
        
        # Buy & Hold benchmark
        bh_returns = self.data['market_returns']
        bh_equity = self.initial_capital * (1 + bh_returns).cumprod()
        self.data['BH_equity'] = bh_equity
        self.results['Buy & Hold'] = {
            'returns': bh_returns,
            'equity': bh_equity,
            'metrics': self._get_metrics(bh_returns)
        }
    
    def _get_metrics(self, returns):
        total_r = (1 + returns).prod() - 1
        years = len(returns) / 252
        ann_r = (1 + total_r) ** (1/years) - 1 if years > 0 else 0
        
        vol = returns.std() * np.sqrt(252)
        sharpe = ann_r / vol if vol > 0 else 0
        
        cum = (1 + returns).cumprod()
        dd = (cum / cum.expanding().max() - 1).min()
        
        wins = (returns > 0).mean()
        
        return {
            'Total Return': f"{total_r:.1%}",
            'Ann Return': f"{ann_r:.1%}",
            'Sharpe': f"{sharpe:.2f}",
            'Max DD': f"{dd:.1%}",
            'Win Rate': f"{wins:.0%}"
        }
    
    def print_table(self):
        """Performance table"""
        print("\n" + "="*70)
        print(f"🏆 {SYMBOL} BACKTEST RESULTS ({PERIOD})")
        print("="*70)
        print(f"{'Strategy':<14} | {'Return':<9} | {'Sharpe':<7} | {'Max DD':<8} | {'Win%':<5}")
        print("-"*70)
        for name, result in self.results.items():
            m = result['metrics']
            print(f"{name:<14} | {m['Total Return']:<9} | {m['Sharpe']:<7} | "
                  f"{m['Max DD']:<8} | {m['Win Rate']:<5}")
        print("="*70)
    
    def plot(self):
        """Interactive chart"""
        os.makedirs('results', exist_ok=True)
        
        fig = make_subplots(rows=2, cols=1, 
                           subplot_titles=(f'Equity Curves - {SYMBOL}', 'Price + Signals'),
                           row_heights=[0.6, 0.4],
                           vertical_spacing=0.08)
        
        colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
        for i, (name, result) in enumerate(self.results.items()):
            fig.add_trace(go.Scatter(x=result['equity'].index, 
                                   y=result['equity'],
                                   name=name,
                                   line=dict(color=colors[i], width=3)), row=1, col=1)
        
        # Price + signals (first strategy)
        strat = list(self.results.values())[0]
        signals = strat['positions']
        buys = self.data[signals == 1]
        sells = self.data[signals == -1]
        
        fig.add_trace(go.Scatter(x=self.data.index, y=self.data['Close'], 
                                name='Price', line=dict(color='black')), row=2, col=1)
        if not buys.empty:
            fig.add_trace(go.Scatter(x=buys.index, y=buys['Close'],
                                   mode='markers', marker=dict(color='green', size=12, symbol='▲'),
                                   name='BUY'), row=2, col=1)
        if not sells.empty:
            fig.add_trace(go.Scatter(x=sells.index, y=sells['Close'],
                                   mode='markers', marker=dict(color='red', size=12, symbol='▼'),
                                   name='SELL'), row=2, col=1)
        
        fig.update_layout(title=f'📈 {SYMBOL} Multi-Strategy Backtest ({PERIOD})',
                         height=800, showlegend=True, hovermode='x unified')
        
        filename = f'results/{SYMBOL}_{PERIOD}_results.html'
        fig.write_html(filename)
        print(f"\n📊 Chart saved: file://{os.path.abspath(filename)}")
        fig.show()

# =============================================================================
# RUN EVERYTHING!
# =============================================================================
def main():
    bt = Backtester()
    bt.fetch_data()
    bt.run_all()
    bt.print_table()
    bt.plot()
    print("\n🎉 DONE! Change SYMBOL/PERIOD at top and re-run!")

if __name__ == "__main__":
    main()