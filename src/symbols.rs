//! Persistence of the tracked symbols and their settings (`tracked_symbols.json`).

use std::{fs, io, path::Path};

use serde_json::{Map, Value};

use crate::model::{MAX_TARGET, Settings, Stock};

pub const FILE_NAME: &str = "tracked_symbols.json";

/// Read the tracked symbols in file order.
pub fn load(path: &Path) -> io::Result<Vec<(String, Settings)>> {
    let entries: Map<String, Value> = serde_json::from_str(&fs::read_to_string(path)?)?;
    entries
        .into_iter()
        .map(|(symbol, settings)| {
            let mut settings: Settings = serde_json::from_value(settings)?;
            // Earlier versions allowed up to 100%.
            settings.target = settings.target.clamp(0.0, MAX_TARGET);
            Ok((symbol.to_uppercase(), settings))
        })
        .collect()
}

/// Write the tracked symbols atomically.
pub fn save(path: &Path, stocks: &[Stock]) -> io::Result<()> {
    let mut entries = Map::new();
    for stock in stocks {
        entries.insert(stock.symbol.clone(), serde_json::to_value(stock.settings)?);
    }
    let tmp = path.with_extension("json.tmp");
    fs::write(&tmp, serde_json::to_string_pretty(&entries)?)?;
    fs::rename(&tmp, path)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trips_in_order_and_fills_defaults() {
        let path = std::env::temp_dir().join(format!("symbols-{}.json", std::process::id()));
        fs::write(
            &path,
            r#"{"spy": {"lookback": 20, "epochs": 300, "target": 20.0}, "AAPL": {}}"#,
        )
        .unwrap();
        let loaded = load(&path).unwrap();
        assert_eq!(
            loaded,
            [
                (
                    "SPY".to_owned(),
                    Settings {
                        lookback: 20,
                        epochs: 300,
                        target: MAX_TARGET,
                        ..Settings::default()
                    }
                ),
                ("AAPL".to_owned(), Settings::default()),
            ]
        );

        let stocks: Vec<_> = loaded
            .iter()
            .cloned()
            .map(|(s, c)| Stock::new(s, c))
            .collect();
        save(&path, &stocks).unwrap();
        assert_eq!(load(&path).unwrap(), loaded);
        fs::remove_file(path).unwrap();
    }
}
