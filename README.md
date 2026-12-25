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

On Windows the scripts also create `StockPredictor.exe` in the project folder. Double-click it to start the app. It uses the Python files and data next to it, so leave it there and make a shortcut if you want it elsewhere. If something goes wrong, details are in `app.log` in the same folder.

To pass the app on, run `build.ps1 -Zip`, which also creates `StockPredictor.zip`. It holds the program with its own copy of Python and all packages, but none of your data or trained models. Nothing has to be installed on the other computer (64-bit Windows 10 or newer): unzip it and double-click `StockPredictor.exe`. Creating the zip for the first time downloads Python and takes a few minutes.

To do it by hand, install the packages with `pip install -r requirements.txt` and start the app with `cargo run --release`.

No API key setup required. Add a symbol and training begins immediately.

The app starts Python itself: a `.venv` in the project directory if there is one, otherwise the `python` on your `PATH`. Set `STOCK_PREDICTOR_PYTHON` to use a specific interpreter. On Linux the window system libraries (including `libxkbcommon-x11`) must be installed.

## System Architecture

More detail, with diagrams: [architecture](docs/architecture.md), [neural network](docs/neural-network.md) and [possible improvements](docs/improvements.md). The diagrams are also in `docs/diagrams`, as PNG and SVG images with their Mermaid source (`.mmd`).

Two processes. The Rust app starts the Python worker and talks to it over stdin/stdout, one JSON object per line (the protocol is described at the top of `worker.py`).

| Rust (`src/`) | Python (`worker.py` and packages) |
|---|---|
| Window, charts, dialogs | Yahoo Finance fetching, technical indicators |
| Job queue: one job at a time per symbol | Neural network, training, prediction |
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
spreadsheets/    - Excel files written by the app
worker.py        - Request loop and data/ML operations
core/interfaces.py             - Abstract base classes for the fetcher and repositories
data/fetcher.py                - Yahoo Finance data fetcher
data/indicators.py             - Technical indicators
ml/network.py                  - Neural network with adjustable layers
ml/trainer.py                  - Data preparation
ml/learner.py                  - Trains towards the target and measures the error
ml/predictor.py                - Prediction and scenario generation
ml/scenario_range.py           - Best and worst case at the target distance
strategies/catalog.py          - The trading strategies and their signals
strategies/mix.py              - Combining strategies and blending them into forecasts
services/trading_service.py    - Data + ML orchestration for one symbol
storage/                       - Model (json), history (csv) and Excel files

assets/fonts/    - IBM Plex Sans (SIL Open Font License)
```

### Neural Network (`ml/network.py`)

```
Input Layer   (lookback × 12 features)
      ↓
Hidden Layers (1 to 4, with 4 to 256 nodes each; 1 × 30 by default, ReLU)
      ↓
Output Layer  (change of Open, High, Low, Close and Volume to the next day)
```

The network learns the change from one day to the next on the last 750 trading days (about three years), using the Adam optimiser and mean squared error. Untrained, it forecasts no change.

### Training Towards a Target (`ml/learner.py`)

The target (±0.50% by default) says how close to the real price the forecast should get. Two groups of 20 days are kept out of training: the older one decides which weights to keep, the latest one measures the error the app shows. Training goes on until the error is within the target on both, or until it has stopped improving. It starts again when a new trading day arrives.

**What to expect:** on 1,800 past forecasts of the six tracked stocks, the network was off by 1.51% on average, and assuming no change by 1.48%. Of the network's forecasts, 26% landed within 0.5% of the real price. No stock got its average error down to 0.5%. A tighter target does not make the forecast itself more accurate.

**Network size** was not the bottleneck. In a test on 48 periods the average error on unseen days was:

| Hidden layers | Error |
|---|---|
| 30 | 1.57% |
| 64 | 1.58% |
| 256 | 1.57% |
| 64, 32 | 1.59% |
| 128, 64 | 1.58% |
| 128, 64, 32 | 1.58% |
| 64, 32, 16, 8 | 1.59% |
| Assuming no change | 1.54% |

What did matter was learning daily changes instead of prices, and three years of data instead of six months: the previous network was off by 3.7% in an earlier test.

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
train             restore weights if saved, train towards the target, predict, save
predict           fetch, predict
update            fetch, train on if a new day or target makes it worthwhile, predict, save
                  the previous prediction is archived in the history by the Rust app
```

A prediction that is not a finite number is rejected, so a diverged model never overwrites the saved weights.

### Excel File Layout

The Excel files are in the `spreadsheets` folder. The app creates it when it starts, and moves files there that an older version left in the project folder.

| File | Contents |
|------|---------|
| `stock_data.xlsx` | One sheet per symbol — append-only OHLCV history; used as the authoritative source for Actual Close in all scoring and score exports |
| `stock_predictions.xlsx` | One sheet per symbol — scenario rows (Best Case / Average Case / Worst Case) |
| `prediction_score.xlsx` | One sheet per symbol — every archived prediction with Predicted Close, Best Case, Worst Case, Actual Close, Error %, In Range, and Direction Correct; unmatched rows show "Pending" or "Not Available" |

### Persistence File Layout

| File | Contents |
|------|---------|
| `stock_models.json` | Network weights and scaler params: the 5 most recent versions per symbol, of which the newest is used |
| `stock_models_history.csv` | Prediction log (Symbol, Date, Avg, Best, Worst) — the last prediction of each of the 5 most recent days per symbol |
| `tracked_symbols.json` | Tracked symbols with their model settings |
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
5. Open "Model settings" to set the target accuracy, network size, lookback and epochs per stock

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
*Model settings tab with the target accuracy and network size of a stock*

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

**What to expect:** on the 1,800 past forecasts described above, the average error was 1.51% for the network, 1.50% for the default 50% mix, 1.55% for the strategies alone and 1.48% when simply assuming no change. The direction was right 53% of the time for the network, 50% for the mix and 49% for the strategies. "Past 10 years" excludes trading costs.

### Scenario Generation

The average case is the forecast. The best and worst case lie the target percentage above and below it, so ±1.00% on a forecast of $200 gives $198 to $202. A narrow range contains the real price less often, which lowers the within-range part of the accuracy score.

## Key Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `target` | 0.5 | Error to train towards and half the width of the range, in percent (0 to 100) |
| `lookback` | 10 | Historical days used as input to the network |
| `layers` | 1 | Hidden layers |
| `nodes` | 30 | Nodes in each hidden layer |
| `epochs` | 200 | Training iterations without improvement before it stops |
| `learning_rate` | 0.0001 | Step size of the Adam optimiser |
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
- A model whose lookback, layers or nodes have changed is trained from scratch, as are models saved before version 1.1

**"Refresh prices" fails:**
- If `stock_data.xlsx` is corrupt or empty, it will be automatically recreated from the current in-memory data

## Disclaimer

**IMPORTANT**: This is an educational project for demonstration purposes only.

- **Not Financial Advice**: Predictions are based on historical patterns and must not be used for actual trading decisions
- **Market Risk**: Stock markets are volatile and past performance is not indicative of future results
- **Model Limitations**: Neural networks have inherent uncertainty — treat outputs as one signal among many

Always consult a qualified financial professional before making investment decisions.
