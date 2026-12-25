# Stock Price Prediction Neural Network

A modular neural network system that fetches stock data from **Yahoo Finance** (no API key required) and predicts OHLCV (Open, High, Low, Close, Volume) prices with scenario analysis, accuracy scoring, and full model persistence. The desktop app and all process orchestration are written in Rust; data handling and the neural network are Python.

## Features

- **Multi-Output Neural Network**: Predicts all price points (Open, High, Low, Close, Volume) simultaneously
- **Advanced Scenario Analysis**: Generates Best Case, Average Case, and Worst Case forecasts
- **Yahoo Finance Integration**: Free, no API key needed — data fetched via `yfinance`
- **Adaptive Learning**: Continues learning from new data on each update cycle
- **Technical Indicators**: RSI, MACD, SMA (20/50), Bollinger Bands, Volume Ratio, Volatility, Momentum
- **Trading Strategies**: 11 researched strategies that can be switched on, tuned, weighted and combined into every forecast, for all stocks or per stock
- **Market Sentiment Analysis**: Bullish/bearish scoring across multiple indicator signals
- **Model Persistence (JSON + CSV)**: Network weights, scaler params, and prediction history saved to `stock_models.json` / `stock_models_history.csv` after every train, predict, and update — model resumes from where it left off on next startup
- **Accuracy Scoring**: Composite 0–100 score with letter grades (A+ → F) measuring price error, directional accuracy, and within-range hits
- **Band Calibration**: Best/worst case bands are automatically widened using historical residuals from `prediction_score.xlsx` when ≥5 matched predictions are available, targeting a 75% in-range rate
- **Native desktop UI (Rust, egui)**: Stocks, Strategies and Model settings tabs, plus chart and score windows. Each forecast is drawn as a range strip: worst to best as a band, the average as a dot, today's price as the centre line
- **Market Status Indicator**: Live color-coded label showing Pre-Market, Open, After-Hours, or Closed (US Eastern time)
- **Interactive Charts**: Per-stock window with price history and forecast band; zoom, pan, box zoom and PNG export (to `charts/`); refreshes when a new prediction arrives
- **Stock Filter**: Search bar in both the Stock Manager and Edit Model tabs to quickly filter tracked symbols by name
- **Model Settings Tab**: Adjust lookback and epoch settings per stock without restarting; changes apply on the next training run
- **Startup Checks**: Python packages and data files are checked before any training starts; missing packages and unreadable files are reported with a way to restart
- **Background Auto-Updates**: Adaptive model updates round-robin across all tracked symbols; predictions refreshed every 5 minutes; `stock_data.xlsx` pulled and saved on launch then every 15 minutes; `stock_predictions.xlsx` and `prediction_score.xlsx` auto-saved every 20 minutes — the UI never freezes
- **Live Current Price**: Current Price column reflects the latest traded price (intraday during market hours, official close after market close) — not a stale end-of-previous-day value
- **Excel Export**: OHLCV history → `stock_data.xlsx`; prediction scenarios → `stock_predictions.xlsx`; full prediction score breakdown → `prediction_score.xlsx`

## Quick Start

You need [Rust](https://rustup.rs) 1.95+ and Python 3.9+.

Linux and macOS:

```bash
./run.sh
```

Windows (PowerShell):

```powershell
powershell -ExecutionPolicy Bypass -File run.ps1
```

The first start takes a few minutes: it puts the Python packages in `.venv` and compiles the app. Later starts only redo what has changed. `build.sh` and `build.ps1` do the same without starting the app.

To do it by hand, install the packages with `pip install -r requirements.txt` and start the app with `cargo run --release`.

No API key setup required. Add a symbol and training begins immediately.

The app starts Python itself: a `.venv` in the project directory if there is one, otherwise the `python` on your `PATH`. Set `STOCK_PREDICTOR_PYTHON` to use a specific interpreter. On Linux the window system libraries (including `libxkbcommon-x11`) must be installed.

## System Architecture

Two processes. The Rust app starts the Python worker and talks to it over stdin/stdout, one JSON object per line (the protocol is described at the top of `worker.py`).

| Rust (`src/`) | Python (`worker.py` and packages) |
|---|---|
| Window, charts, dialogs | Yahoo Finance fetching, technical indicators |
| Job queue: one job at a time per symbol | Neural network, training, prediction, calibration |
| Schedules for updates, predictions, data and exports | Reading and writing the xlsx, csv and model files |
| Accuracy scoring, tracked symbols, startup checks | |

### Package Layout

```
src/
  main.rs        - Entry point
  engine.rs      - Background thread: worker lifecycle, job queues, schedules, exports
  worker.rs      - Client for the Python worker process
  model.rs       - State shared between the engine and the UI
  scoring.rs     - Composite 0-100 accuracy score
  market.rs      - US market session
  symbols.rs     - tracked_symbols.json
  strategies.rs  - Strategy mixes, strategies.json
  ui/            - theme, stocks, strategies and settings tabs, chart, score and startup views

tests/           - Python regression tests
worker.py        - Request loop and data/ML operations
core/interfaces.py             - Abstract base classes for the fetcher and repositories
data/fetcher.py                - Yahoo Finance data fetcher
data/indicators.py             - Technical indicators
ml/network.py                  - Two-layer neural network
ml/trainer.py                  - Data preparation and training loop
ml/predictor.py                - Prediction and scenario generation
ml/calibration.py              - Band calibration from historical errors
strategies/catalog.py          - The trading strategies and their signals
strategies/mix.py              - Combining strategies and blending them into forecasts
services/trading_service.py    - Data + ML orchestration for one symbol
storage/                       - Model (json), history (csv) and Excel files

assets/fonts/    - IBM Plex Sans (SIL Open Font License)
```

### Neural Network (`ml/network.py`)

`NeuralNetwork` — custom two-layer network (ReLU hidden, linear output):

```
Input Layer  (lookback_window × 12 features)
      ↓
Hidden Layer (30 neurons, ReLU + Monte Carlo noise at inference)
      ↓
Output Layer (5 outputs: Open, High, Low, Close, Volume)
```

Training uses He initialisation, MSE loss, and an adaptive learning rate that halves when gradient variance is high.

**12 features per time step:**
1. Open
2. High
3. Low
4. Close
5. Volume
6. SMA-20
7. RSI (14-period)
8. Volume Ratio (vs 20-day average)
9. Volatility (20-day std)
10. MACD
11. MACD Signal
12. Price Momentum (10-day)

### Accuracy Scoring (`src/scoring.rs`)

Composite score (0–100) from three components:

| Component | Weight | What it measures |
|-----------|--------|-----------------|
| MAPE accuracy | 50% | How close the predicted close was |
| Directional accuracy | 30% | Did the model get up/down right? |
| Within-range accuracy | 20% | Did the actual close land inside the best/worst band? |

Letter grades: A+ (≥93) → F (<20). Scores update automatically after every prediction cycle. Actual close values are read directly from `stock_data.xlsx` so scoring, the score viewer, and `prediction_score.xlsx` all share the same authoritative OHLCV source.

![Prediction Score](figures/prediction_score.png)
*Prediction score breakdown with letter grades and per-prediction accuracy metrics*

### Job Flow

```
train             restore weights if saved (then ~20% of the epochs), rescale to current
                  prices, train, predict, save
predict / update  fetch (update also learns from the latest days), predict, save the model
                  the previous prediction is archived in the history by the Rust app
```

A prediction that is not a finite number is rejected, so a diverged model never overwrites the saved weights.

### Excel File Layout

| File | Contents |
|------|---------|
| `stock_data.xlsx` | One sheet per symbol — append-only OHLCV history; used as the authoritative source for Actual Close in all scoring and score exports |
| `stock_predictions.xlsx` | One sheet per symbol — scenario rows (Best Case / Average Case / Worst Case) |
| `prediction_score.xlsx` | One sheet per symbol — every archived prediction with Predicted Close, Best Case, Worst Case, Actual Close, Error %, In Range, and Direction Correct; unmatched rows show "Pending" or "Not Available" |

### Persistence File Layout

| File | Contents |
|------|---------|
| `stock_models.json` | Network weights and scaler params per symbol |
| `stock_models_history.csv` | Prediction log (Symbol, Date, Avg, Best, Worst) — up to 5 most recent entries per symbol |
| `tracked_symbols.json` | Tracked symbols with lookback and epoch settings |
| `strategies.json` | Strategy mixes: the shared one and those of single stocks (created on the first change) |

### Market Status Indicator

The header shows the current US market session based on Eastern time:

| Status | Hours (ET) |
|--------|-----------|
| Pre-market | 4:00 AM - 9:30 AM |
| Open | 9:30 AM - 4:00 PM |
| After hours | 4:00 PM - 8:00 PM |
| Closed | All other times |

## Usage

### GUI Workflow

![Stock Tracker](figures/stock_tracker.png)
*Stocks tab with prices, next-day ranges and signals*

1. Start the app with `./run.sh` or `run.ps1`
2. Enter a stock symbol (e.g. AAPL) and click "Add and train"
3. Watch training progress under Activity
4. Select a stock for its chart and score; hold Ctrl or Shift to select several
5. Open "Model settings" to adjust lookback and epochs per stock

### Buttons

| Button | Action |
|--------|--------|
| Add and train | Track a symbol and train its network (resumes from saved weights if available) |
| Show chart | Price history and forecast of the selected stock |
| View score | Accuracy score and all archived predictions of the selected stock |
| Remove | Stop tracking the selected stocks |
| Predict all | Refresh predictions for every stock (automatic every 5 minutes) |
| Update all | Learn from the latest days, then predict, for every stock |
| Refresh prices | Fetch prices and save them to `stock_data.xlsx` (automatic every 15 minutes) |
| Export predictions | Append current predictions to `stock_predictions.xlsx` (automatic every 20 minutes) |
| Export scores | Write the score breakdown to `prediction_score.xlsx` (automatic every 20 minutes) |

![Stock Graph](figures/stock_graph.png)
*Per-stock chart popup with actual price history and best/average/worst case forecast bands*

![Model settings](figures/edit_model.png)
*Model settings tab for adjusting lookback and epoch settings per stock*

### Strategies

![Strategies](figures/strategies.png)
*Strategies tab: signals and past results of each strategy for one stock*

The Strategies tab holds one mix for all stocks; any stock can have its own instead. In a mix you choose:

- **Which strategies** take part, with their settings and weights
- **How they combine**: a weighted average (a strategy without a signal counts as zero), or agreement (a signal only when every strategy that has one points the same way)
- **Their share of the forecast**, from the neural network alone (0%) to the strategies alone (100%); 50% by default

Changes affect forecasts after "Apply to forecasts". Signals and past results update while you edit.

| Strategy | Signal | In the default mix |
|---|---|---|
| Long-term trend | Above or below the 200-day average | Yes |
| 12-month momentum | Direction of the past 252 days | Yes |
| All-time high | Weekly close at a new high, 10 ATR trailing stop | |
| Donchian breakout | Break of the 20-day range, exit on the 10-day range | |
| 9/20 EMA cross | Fast average above or below the slow one | |
| Internal bar strength | Close near the day's low (buy) or high (sell) | Yes |
| RSI(2) pullback | Sharp dip in an uptrend | |
| Multiple days down | Three falling days in an uptrend | Yes |
| Bollinger reversal | Close outside the bands, traded against | |
| Bear-market RSI | Sharp rally in a downtrend (sells only) | |
| Chaikin money flow | Volume behind closes near the high or low | |

The rules and evidence come from the [Arcane-Index](https://github.com/LyCh1e/Arcane-Index) finance wiki. It did not have the exact rules for Multiple days down and Bear-market RSI, so their defaults are assumptions. Its intraday, pairs, futures, options and crypto strategies are left out, as they need data this app does not have.

How a forecast is blended: a unanimous signal expects a move of half the stock's typical daily move (20-day volatility), and no signal expects no change. The forecast is the weighted average of that price and the network's. The assumption of half a daily move is not from the research.

**What to expect:** in a test on 300 past days of the six tracked stocks, the average next-day error was 3.7% for the network, 2.3% for the default 50% mix, 1.7% for the strategies alone and 1.5% when simply assuming no change. The mix is closer mainly because it stays near today's price; it got the direction right 54% of the time against 53% for the network. "Past 10 years" excludes trading costs.

### Scenario Generation

Three scenarios are derived from the base prediction by applying volatility multipliers shaped by:
- Current RSI and MACD readings
- Market sentiment score
- Recent price volatility
- Model confidence

## Key Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `lookback_window` | 10 | Historical days used as input to the network |
| `hidden_size` | 30 | Neurons in the hidden layer |
| `learning_rate` | 0.001 | Initial LR; halved when gradient variance is high |
| `epochs` | 200 | Training iterations (full train); ~20% for resume |
| `input_features` | 12 | Features per time step |
| `outputs` | 5 | Predicted values (OHLCV) |

## Technical Indicators

1. **Moving Averages** — SMA-20, SMA-50
2. **RSI** — 14-period Relative Strength Index
3. **Bollinger Bands** — 20-day, ±2 std
4. **MACD** — (12, 26, 9)
5. **Volume Indicators** — SMA, ratio vs average
6. **Volatility** — 20-day standard deviation
7. **Price Momentum** — 10-day
8. **Support & Resistance** levels
9. **Trend Analysis** — short and long term

## Tests

```bash
python -m unittest discover tests
```

```bash
cargo test
```

## Troubleshooting

**Missing packages:** run `./build.sh` or `build.ps1`. If that does not help, delete the `.venv` directory and run it again.

**"Could not fetch … from Yahoo Finance":**
- Verify the ticker is valid on Yahoo Finance (e.g. `AAPL`, `MSFT`, `SPY`)
- Check your internet connection
- `yfinance` may be temporarily rate-limited; stocks marked "Failed" are retried every 5 minutes
- Prices are never made up: when a fetch fails, nothing is saved for that stock

**App not starting:** run it from a terminal with `./run.sh` or `run.ps1`; the worker's Python errors are printed there.

**Weights not loading on startup:**
- `stock_models.json` is created after the first successful training run
- If the saved `input_size` doesn't match the current feature count (e.g. after a feature set change), the model logs a warning and retrains from scratch

**"Refresh prices" fails:**
- If `stock_data.xlsx` is corrupt or empty, it will be automatically recreated from the current in-memory data

## Disclaimer

**IMPORTANT**: This is an educational project for demonstration purposes only.

- **Not Financial Advice**: Predictions are based on historical patterns and must not be used for actual trading decisions
- **Market Risk**: Stock markets are volatile and past performance is not indicative of future results
- **Model Limitations**: Neural networks have inherent uncertainty — treat outputs as one signal among many

Always consult a qualified financial professional before making investment decisions.
