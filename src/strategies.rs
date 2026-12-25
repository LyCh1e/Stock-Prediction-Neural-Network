//! Strategy mixes: which trading strategies shape a forecast, and how much (`strategies.json`).
//!
//! The strategies themselves are defined and computed in Python (`strategies/`); the worker sends
//! their descriptions at startup, so this side only stores and edits the settings.

use std::{collections::BTreeMap, fs, io, path::Path};

use serde::{Deserialize, Serialize};

pub const FILE_NAME: &str = "strategies.json";

/// A strategy as described by the Python worker.
#[derive(Clone, Debug, Deserialize)]
pub struct Definition {
    pub id: String,
    pub name: String,
    pub kind: String,
    pub rule: String,
    pub evidence: String,
    pub source: String,
    pub params: Vec<Param>,
}

#[derive(Clone, Debug, Deserialize)]
pub struct Param {
    pub id: String,
    pub label: String,
    pub default: f64,
    pub min: f64,
    pub max: f64,
    pub step: f64,
}

#[derive(Clone, Debug, Default, Deserialize)]
pub struct Catalog {
    pub strategies: Vec<Definition>,
    pub default_mix: Mix,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Rule {
    /// Weighted average of all enabled strategies.
    #[default]
    Average,
    /// A signal only if every strategy with an opinion agrees.
    Agreement,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Choice {
    pub enabled: bool,
    pub weight: f64,
    #[serde(default)]
    pub params: BTreeMap<String, f64>,
}

/// The strategies combined into a forecast.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Mix {
    /// Share of the forecast decided by the strategies, in percent; the network has the rest.
    pub influence: u32,
    pub rule: Rule,
    pub strategies: BTreeMap<String, Choice>,
}

impl Mix {
    /// Add what `catalog` has and this mix lacks, as after an update that brings new strategies.
    fn complete(&mut self, catalog: &Catalog) {
        for (id, default) in &catalog.default_mix.strategies {
            let choice = self.strategies.entry(id.clone()).or_insert(Choice {
                enabled: false,
                ..default.clone()
            });
            for (param, value) in &default.params {
                choice.params.entry(param.clone()).or_insert(*value);
            }
        }
    }
}

/// The mix shared by all stocks, and the stocks that have their own.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Book {
    pub shared: Mix,
    #[serde(default)]
    pub own: BTreeMap<String, Mix>,
}

impl Book {
    pub fn mix_for(&self, symbol: &str) -> &Mix {
        self.own.get(symbol).unwrap_or(&self.shared)
    }

    /// Read the saved mixes, or start with the default one if nothing has been saved yet.
    pub fn load(path: &Path, catalog: &Catalog) -> io::Result<Self> {
        let mut book: Self = match fs::read_to_string(path) {
            Ok(text) => serde_json::from_str(&text)?,
            Err(err) if err.kind() == io::ErrorKind::NotFound => Self {
                shared: catalog.default_mix.clone(),
                own: BTreeMap::new(),
            },
            Err(err) => return Err(err),
        };
        book.shared.complete(catalog);
        book.own.values_mut().for_each(|mix| mix.complete(catalog));
        Ok(book)
    }

    /// Write the mixes atomically.
    pub fn save(&self, path: &Path) -> io::Result<()> {
        let tmp = path.with_extension("json.tmp");
        fs::write(&tmp, serde_json::to_string_pretty(self)?)?;
        fs::rename(&tmp, path)
    }
}

/// How often a signal was right about the next day.
#[derive(Clone, Copy, Debug, Deserialize)]
pub struct Record {
    pub days: u32,
    pub right: f64,
    /// Average next-day move in the direction of the signal, as a fraction.
    #[serde(rename = "move")]
    pub gain: f64,
}

#[derive(Clone, Copy, Debug, Deserialize)]
pub struct Reading {
    /// Today's signal: 1 buy, -1 sell, 0 none; `None` without enough price history.
    pub signal: Option<f64>,
    pub record: Option<Record>,
}

/// What a mix says about one stock today, and how it did in the past.
#[derive(Clone, Debug, Deserialize)]
pub struct Evaluation {
    pub score: Option<f64>,
    pub record: Option<Record>,
    pub readings: BTreeMap<String, Reading>,
    /// Always holding the stock over the same period.
    pub baseline: Record,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn catalog() -> Catalog {
        serde_json::from_str(
            r#"{"strategies": [], "default_mix": {"influence": 50, "rule": "average", "strategies": {
                "ibs": {"enabled": true, "weight": 1.0, "params": {"buy": 0.2, "sell": 0.8}},
                "rsi2": {"enabled": true, "weight": 1.0, "params": {"buy": 5}}}}}"#,
        )
        .unwrap()
    }

    #[test]
    fn starts_with_the_default_mix_and_round_trips() {
        let path = std::env::temp_dir().join(format!("strategies-{}.json", std::process::id()));
        let mut book = Book::load(&path, &catalog()).unwrap();
        assert_eq!(book.shared, catalog().default_mix);

        let mut own = book.shared.clone();
        own.influence = 80;
        own.rule = Rule::Agreement;
        book.own.insert("SPY".into(), own.clone());
        book.save(&path).unwrap();
        let loaded = Book::load(&path, &catalog()).unwrap();
        fs::remove_file(path).unwrap();
        assert_eq!(loaded, book);
        assert_eq!(loaded.mix_for("SPY"), &own);
        assert_eq!(loaded.mix_for("AAPL"), &book.shared);
    }

    #[test]
    fn strategies_missing_from_a_saved_mix_are_added_switched_off() {
        let mut mix: Mix = serde_json::from_str(
            r#"{"influence": 10, "rule": "average",
                "strategies": {"ibs": {"enabled": true, "weight": 2.0, "params": {"buy": 0.3}}}}"#,
        )
        .unwrap();
        mix.complete(&catalog());
        assert_eq!(mix.strategies["ibs"].params["buy"], 0.3);
        assert_eq!(mix.strategies["ibs"].params["sell"], 0.8);
        assert!(!mix.strategies["rsi2"].enabled);
    }
}
