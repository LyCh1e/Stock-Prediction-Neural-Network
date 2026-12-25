//! Shared state: written by the engine thread, rendered by the UI thread.

use std::collections::VecDeque;

use chrono::{Local, NaiveDate, NaiveDateTime, NaiveTime};
use serde::{Deserialize, Serialize};

use crate::{
    scoring::ScoreReport,
    strategies::{Book, Catalog, Evaluation},
};

const MAX_LOG_LINES: usize = 1000;

/// Trading day and its closing price.
pub type Close = (NaiveDate, f64);

/// Latest forecast for one symbol, as reported by the Python worker.
#[derive(Clone, Debug, Deserialize)]
pub struct Prediction {
    pub current_price: f64,
    pub confidence: f64,
    pub sentiment: String,
    pub recommendation: String,
    pub best: f64,
    pub avg: f64,
    pub worst: f64,
    /// The average before the strategies were blended in.
    pub network: f64,
    /// Combined strategy signal from -1 (sell) to 1 (buy), if any strategy took part.
    pub strategy_score: Option<f64>,
    /// How far the network was off on recent days it had not learned from, as a fraction.
    pub error: f64,
    /// The same when simply assuming that the price stays as it is.
    pub no_change: f64,
    pub learning: Learning,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Learning {
    /// Still improving; the next update trains on.
    Improving,
    Reached,
    /// More training no longer helps.
    LevelledOff,
}

/// One archived prediction.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct HistoryEntry {
    pub date: NaiveDateTime,
    pub avg: f64,
    pub best: f64,
    pub worst: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Settings {
    #[serde(default = "default_lookback")]
    pub lookback: u32,
    #[serde(default = "default_epochs")]
    pub epochs: u32,
    /// The error to train towards, and the width of the range on either side, in percent.
    #[serde(default = "default_target")]
    pub target: f64,
    /// Hidden layers of the network, and the nodes in each.
    #[serde(default = "default_layers")]
    pub layers: u32,
    #[serde(default = "default_nodes")]
    pub nodes: u32,
}

fn default_lookback() -> u32 {
    10
}

fn default_epochs() -> u32 {
    200
}

fn default_target() -> f64 {
    0.5
}

fn default_layers() -> u32 {
    1
}

fn default_nodes() -> u32 {
    30
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            lookback: default_lookback(),
            epochs: default_epochs(),
            target: default_target(),
            layers: default_layers(),
            nodes: default_nodes(),
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum StockStatus {
    Training,
    Ready,
    Error(String),
}

#[derive(Clone, Debug)]
pub struct Stock {
    pub symbol: String,
    pub settings: Settings,
    pub status: StockStatus,
    pub prediction: Option<Prediction>,
    pub closes: Vec<Close>,
    pub history: Vec<HistoryEntry>,
}

impl Stock {
    pub fn new(symbol: String, settings: Settings) -> Self {
        Self {
            symbol,
            settings,
            status: StockStatus::Training,
            prediction: None,
            closes: Vec::new(),
            history: Vec::new(),
        }
    }

    /// Move the current prediction into the history, replacing any entry from the same day.
    /// Returns whether anything was archived.
    pub fn archive_prediction(&mut self, now: NaiveDateTime) -> bool {
        let Some(p) = &self.prediction else {
            return false;
        };
        // The worst case is zero with a target of 100%.
        let valid = |v: f64| v.is_finite() && v >= 0.0;
        if p.avg <= 0.0 || ![p.avg, p.best, p.worst].into_iter().all(valid) {
            return false;
        }
        let entry = HistoryEntry {
            date: now,
            avg: p.avg,
            best: p.best,
            worst: p.worst,
        };
        match self
            .history
            .iter_mut()
            .find(|e| e.date.date() == now.date())
        {
            Some(existing) => *existing = entry,
            None => self.history.push(entry),
        }
        true
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum CheckState {
    Ok,
    New,
    Error,
}

#[derive(Clone, Debug, Deserialize)]
pub struct CheckItem {
    pub name: String,
    pub state: CheckState,
}

#[derive(Clone, Debug)]
pub enum Phase {
    /// Dependency and data-file checks; `error` is set when the app cannot continue.
    Startup {
        packages: Vec<CheckItem>,
        files: Vec<CheckItem>,
        error: Option<String>,
        /// Whether the Python part of the app is being unpacked.
        unpacking: bool,
    },
    Running,
}

impl Phase {
    pub fn startup() -> Self {
        Self::Startup {
            packages: Vec::new(),
            files: Vec::new(),
            error: None,
            unpacking: false,
        }
    }
}

/// A message box to show to the user.
#[derive(Clone, Debug)]
pub struct Dialog {
    pub title: String,
    pub text: String,
}

impl Dialog {
    pub fn new(title: impl Into<String>, text: impl Into<String>) -> Self {
        Self {
            title: title.into(),
            text: text.into(),
        }
    }
}

/// Outcome of the most recent Yahoo Finance pull.
#[derive(Clone, Debug)]
pub struct LastPull {
    pub symbol: String,
    pub time: NaiveTime,
    pub ok: bool,
}

#[derive(Debug)]
pub struct State {
    pub phase: Phase,
    pub stocks: Vec<Stock>,
    pub log: VecDeque<String>,
    pub status: String,
    pub last_pull: Option<LastPull>,
    pub dialogs: VecDeque<Dialog>,
    pub score: Option<ScoreReport>,
    pub catalog: Catalog,
    pub strategies: Book,
    /// Signals for the stock open in the strategies tab; `None` while they are computed.
    pub evaluation: Option<Result<Evaluation, String>>,
}

impl State {
    pub fn new() -> Self {
        Self {
            phase: Phase::startup(),
            stocks: Vec::new(),
            log: VecDeque::new(),
            status: "Ready — add stocks to begin".into(),
            last_pull: None,
            dialogs: VecDeque::new(),
            score: None,
            catalog: Catalog::default(),
            strategies: Book::default(),
            evaluation: None,
        }
    }

    pub fn stock(&self, symbol: &str) -> Option<&Stock> {
        self.stocks.iter().find(|s| s.symbol == symbol)
    }

    pub fn stock_mut(&mut self, symbol: &str) -> Option<&mut Stock> {
        self.stocks.iter_mut().find(|s| s.symbol == symbol)
    }

    pub fn log(&mut self, message: impl AsRef<str>) {
        if self.log.len() == MAX_LOG_LINES {
            self.log.pop_front();
        }
        self.log.push_back(format!(
            "[{}] {}",
            Local::now().format("%H:%M:%S"),
            message.as_ref()
        ));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn at(day: u32, hour: u32) -> NaiveDateTime {
        NaiveDate::from_ymd_opt(2026, 5, day)
            .unwrap()
            .and_hms_opt(hour, 0, 0)
            .unwrap()
    }

    fn stock_with_prediction(avg: f64) -> Stock {
        let mut stock = Stock::new("SPY".into(), Settings::default());
        stock.prediction = Some(Prediction {
            current_price: 100.0,
            confidence: 0.8,
            sentiment: "Neutral".into(),
            recommendation: "HOLD".into(),
            best: avg + 1.0,
            avg,
            worst: avg - 1.0,
            network: avg,
            strategy_score: None,
            error: 0.01,
            no_change: 0.01,
            learning: Learning::LevelledOff,
        });
        stock
    }

    #[test]
    fn archiving_keeps_one_entry_per_day() {
        let mut stock = stock_with_prediction(100.0);
        assert!(stock.archive_prediction(at(4, 9)));
        stock.prediction.as_mut().unwrap().avg = 101.0;
        assert!(stock.archive_prediction(at(4, 15)));
        assert!(stock.archive_prediction(at(5, 9)));

        let archived: Vec<_> = stock.history.iter().map(|e| (e.date, e.avg)).collect();
        assert_eq!(archived, [(at(4, 15), 101.0), (at(5, 9), 101.0)]);
    }

    #[test]
    fn invalid_or_missing_predictions_are_not_archived() {
        assert!(!Stock::new("SPY".into(), Settings::default()).archive_prediction(at(4, 9)));
        assert!(!stock_with_prediction(f64::NAN).archive_prediction(at(4, 9)));
        assert!(!stock_with_prediction(0.5).archive_prediction(at(4, 9))); // worst < 0
        // A target of 100% puts the worst case at zero.
        assert!(stock_with_prediction(1.0).archive_prediction(at(4, 9)));
    }
}
