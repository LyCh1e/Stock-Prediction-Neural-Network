# Architecture

How the parts of the app work together. The network itself is described in [neural-network.md](neural-network.md).

## Overview

Two processes. The Rust app starts the Python worker and exchanges JSON lines with it.

```mermaid
flowchart LR
    U(["User"]) <--> UI
    subgraph rust["Rust app (src/)"]
        UI["Window<br/>ui/"]
        ST[("Shared state<br/>model.rs")]
        EN["Engine thread<br/>engine.rs<br/>job queues, schedules"]
        SC["Accuracy scores<br/>scoring.rs"]
        WC["Worker client<br/>worker.rs"]
        UI -- "commands" --> EN
        EN -- "writes" --> ST
        ST -- "drawn by" --> UI
        EN --> SC
        EN <--> WC
    end
    subgraph python["Python worker (worker.py)"]
        BE["Request loop<br/>and operations"]
        DA["Prices and indicators<br/>data/"]
        ML["Neural network<br/>ml/"]
        SG["Strategies<br/>strategies/"]
        FI["File access<br/>storage/"]
        BE --> DA & ML & SG & FI
    end
    WC <-- "JSON lines over<br/>stdin and stdout" --> BE
    DA <--> Y(["Yahoo Finance"])
    EN <--> F1[("tracked_symbols.json<br/>strategies.json")]
    FI <--> F2[("stock_models.json<br/>stock_models_history.csv<br/>spreadsheets/*.xlsx")]
```

## From prices to a forecast

```mermaid
flowchart TD
    Y(["Yahoo Finance"]) --> P["Daily prices"]
    P --> I["Technical indicators"]
    I --> N["Neural network"]
    P --> S["Trading strategies<br/>combined into one signal"]
    N -- "network price" --> B["Blend<br/>50% each by default"]
    S -- "strategy price" --> B
    B --> A["Forecast<br/>average case"]
    T["Target, e.g. ±0.50%"] --> R["Best and worst case"]
    A --> R
    T --> L["Training"]
    I --> L
    L -- "weights" --> N
    A --> W["Stocks tab, chart, history"]
    R --> W
```

## One update

```mermaid
sequenceDiagram
    participant E as Engine (Rust)
    participant W as Worker (Python)
    participant Y as Yahoo Finance
    E->>W: update SPY, with its settings and strategies
    W->>Y: latest prices
    Y-->>W: prices
    W->>W: train on, if a new day or target makes it worthwhile
    W->>W: forecast, blend with the strategies, set the range
    W->>W: save the weights
    W-->>E: forecast, error and closing prices
    E->>E: archive the forecast, update the window
    E->>W: save the history
```

Each stock has its own queue, so one stock never runs two jobs at once while different stocks run side by side. A stock whose first training fails, for example without an internet connection, is tried again every 5 minutes.

## Automatic jobs

| Job | How often |
|---|---|
| Update one stock, taking turns | Every 3.6 seconds |
| Predict every stock | Every 5 minutes |
| Refresh and save prices | Every 15 minutes |
| Export forecasts and scores | Every 20 minutes |
