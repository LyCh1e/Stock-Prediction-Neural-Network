# Neural network

How the network of one stock is built, what each node does, and how it is trained. Every tracked stock has its own network. For the app around it, see [architecture.md](architecture.md); for ideas to make it better, see [improvements.md](improvements.md).

## Structure

A feed-forward network: every node is connected to every node of the next layer. By default there is one hidden layer of 30 nodes.

```mermaid
flowchart LR
    subgraph input["Input layer: lookback × 12 nodes"]
        direction TB
        D1["Oldest day<br/>12 features"]
        D2["…"]
        D3["Latest day<br/>12 features"]
    end
    subgraph hidden["Hidden layers: 1 to 4, default 1"]
        direction TB
        H1["ReLU node 1"]
        H2["…"]
        H3["ReLU node 30"]
    end
    subgraph output["Output layer: 5 linear nodes"]
        direction TB
        O1["Change of open"]
        O2["Change of high"]
        O3["Change of low"]
        O4["Change of close"]
        O5["Change of volume"]
    end
    D1 --> H1 & H2 & H3
    D2 --> H1 & H2 & H3
    D3 --> H1 & H2 & H3
    H1 --> O1 & O2 & O3 & O4 & O5
    H2 --> O1 & O2 & O3 & O4 & O5
    H3 --> O1 & O2 & O3 & O4 & O5
```

| Layer | Nodes | What a node computes |
|---|---|---|
| Input | lookback × 12 (120 for 10 days) | Nothing; it holds one feature of one day |
| Hidden | 30 by default, 4 to 256 | `max(0, weights · inputs + bias)` (ReLU) |
| Output | 5 | `weights · inputs + bias` (linear) |

With a lookback of 10 days this gives 3,785 adjustable numbers: 120 × 30 + 30 between input and hidden layer, and 30 × 5 + 5 between hidden and output layer. The lookback, the number of hidden layers and the nodes in each are set per stock under "Model settings".

## Input nodes

Each day in the lookback window supplies the same 12 features. Each is scaled with its mean and spread over the training days.

| # | Feature | Meaning |
|---|---|---|
| 1 | `open` | First price of the day |
| 2 | `high` | Highest price |
| 3 | `low` | Lowest price |
| 4 | `close` | Last price |
| 5 | `volume` | Shares traded |
| 6 | `sma_20` | Average close of 20 days |
| 7 | `rsi` | Relative strength index, 14 days |
| 8 | `volume_ratio` | Volume compared with its 20-day average |
| 9 | `volatility` | Spread of the daily changes over 20 days |
| 10 | `macd` | Fast minus slow average (12 and 26 days) |
| 11 | `macd_signal` | 9-day average of the MACD |
| 12 | `momentum` | Price change over 10 days |

## Output nodes

The five outputs are the changes of open, high, low, close and volume from the latest day to the next, divided by their usual size. The forecast price is:

```
next close = latest close × (1 + output × usual daily change)
```

The output weights start at zero, so an untrained network forecasts no change.

## Training

```mermaid
flowchart TD
    A["Latest 750 trading days"] --> B["Training days<br/>all but the last 40"]
    A --> C["Selection days<br/>20 days"]
    A --> D["Measuring days<br/>latest 20 days"]
    B --> E["Train 20 epochs<br/>Adam, mean squared error"]
    E --> F{"Error on the selection<br/>days lower than before?"}
    C --> F
    F -- Yes --> G["Keep these weights"]
    G --> M["Measure the error<br/>shown in the app"]
    D --> M
    M --> H{"Within the target on<br/>both groups of days?"}
    H -- Yes --> R["Target reached"]
    H -- No --> E
    F -- No --> I{"Epochs setting used up<br/>without a better result?"}
    I -- No --> E
    I -- Yes --> L["Levelled off: wait for<br/>the next trading day"]
```

The network never learns from the last 40 days. That is why the error in the app is close to what to expect from a new forecast, and higher than the error on days it was trained on. One round also ends after 5,000 epochs; the next update carries on from there.

## Where it is in the code

| File | Contents |
|---|---|
| `ml/network.py` | Layers, forward and backward pass, Adam optimiser |
| `ml/trainer.py` | Features, scaling, windows of days |
| `ml/learner.py` | Training towards the target, measuring the error |
| `ml/predictor.py` | Turning the output into a forecast |
| `ml/scenario_range.py` | Best and worst case at the target distance |
