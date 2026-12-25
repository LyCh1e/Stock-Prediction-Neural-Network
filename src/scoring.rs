//! Composite accuracy scoring of archived predictions against actual closes.
//! Score = 50% price closeness + 30% directional accuracy + 20% within-range accuracy.
//!
//! The score window and `prediction_score.xlsx` are both built from the same [`ScoreReport`].

use std::collections::{BTreeMap, HashMap};

use chrono::{Datelike, NaiveDate, NaiveDateTime, Weekday};
use serde_json::{Value, json};

use crate::model::{Close, HistoryEntry};

const WEIGHT_PRICE: f64 = 0.50;
const WEIGHT_DIRECTION: f64 = 0.30;
const WEIGHT_RANGE: f64 = 0.20;
const PRICE_DECAY: f64 = 0.15;

/// How a prediction compared with the actual close of its day.
#[derive(Clone, Debug, PartialEq)]
pub struct Outcome {
    pub actual: f64,
    pub error_pct: f64,
    pub in_range: bool,
    /// Whether up/down was called correctly; `None` without an earlier close to compare with.
    pub direction_correct: Option<bool>,
}

#[derive(Clone, Debug)]
pub struct ScoreRow {
    pub prediction: HistoryEntry,
    pub outcome: Option<Outcome>,
}

impl ScoreRow {
    /// Weekend predictions never get an actual close.
    pub fn is_weekend(&self) -> bool {
        matches!(self.prediction.date.weekday(), Weekday::Sat | Weekday::Sun)
    }

    pub fn date_label(&self) -> String {
        self.prediction.date.format("%Y-%m-%d %H:%M").to_string()
    }
}

/// Component scores are 0–100; fractions are 0–1.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Totals {
    pub score: f64,
    pub mean_error_pct: f64,
    pub price_score: f64,
    pub direction_accuracy: f64,
    pub range_accuracy: f64,
}

#[derive(Clone, Debug)]
pub struct ScoreReport {
    pub symbol: String,
    /// Oldest first.
    pub rows: Vec<ScoreRow>,
    pub matched: usize,
    /// `None` until at least one prediction has an actual close.
    pub totals: Option<Totals>,
}

/// Merge history sources into one entry per day, later sources winning, oldest first.
pub fn merge_history<'a>(
    sources: impl IntoIterator<Item = &'a [HistoryEntry]>,
) -> Vec<HistoryEntry> {
    let mut by_day = BTreeMap::new();
    for entry in sources.into_iter().flatten() {
        by_day.insert(entry.date.date(), entry.clone());
    }
    by_day.into_values().collect()
}

/// Score every prediction whose day has a final close, i.e. days before `today`.
pub fn score(
    symbol: &str,
    history: &[HistoryEntry],
    closes: &[Close],
    today: NaiveDate,
) -> ScoreReport {
    let close_by_day: HashMap<NaiveDate, f64> = closes.iter().copied().collect();
    let rows: Vec<ScoreRow> = history
        .iter()
        .map(|p| {
            let day = p.date.date();
            let outcome = close_by_day
                .get(&day)
                .filter(|_| day < today)
                .map(|&actual| compare(p, actual, previous_close(p.date, closes)));
            ScoreRow {
                prediction: p.clone(),
                outcome,
            }
        })
        .collect();

    let outcomes: Vec<&Outcome> = rows.iter().filter_map(|r| r.outcome.as_ref()).collect();
    let (matched, totals) = (outcomes.len(), totals(&outcomes));
    ScoreReport {
        symbol: symbol.to_owned(),
        rows,
        matched,
        totals,
    }
}

fn compare(p: &HistoryEntry, actual: f64, previous: Option<f64>) -> Outcome {
    Outcome {
        actual,
        error_pct: (p.avg - actual).abs() / (actual.abs() + 1e-8) * 100.0,
        in_range: p.best.min(p.worst) <= actual && actual <= p.best.max(p.worst),
        direction_correct: previous.map(|prev| (p.avg >= prev) == (actual >= prev)),
    }
}

/// Close of the last trading day before the prediction was made.
fn previous_close(date: NaiveDateTime, closes: &[Close]) -> Option<f64> {
    closes
        .iter()
        .rev()
        .find(|(day, _)| *day < date.date())
        .map(|(_, close)| *close)
}

fn totals(outcomes: &[&Outcome]) -> Option<Totals> {
    let mean_error_pct = mean(outcomes.iter().map(|o| o.error_pct))?;
    let range_accuracy = mean(outcomes.iter().map(|o| f64::from(u8::from(o.in_range))))?;
    let direction_accuracy = mean(
        outcomes
            .iter()
            .filter_map(|o| o.direction_correct)
            .map(|ok| f64::from(u8::from(ok))),
    )
    .unwrap_or(0.5);

    let price = (-PRICE_DECAY * mean_error_pct).exp();
    let raw = WEIGHT_PRICE * price
        + WEIGHT_DIRECTION * direction_accuracy
        + WEIGHT_RANGE * range_accuracy;
    Some(Totals {
        score: round_to((raw * 100.0).clamp(0.0, 100.0), 1),
        mean_error_pct,
        price_score: price * 100.0,
        direction_accuracy,
        range_accuracy,
    })
}

fn mean(values: impl Iterator<Item = f64>) -> Option<f64> {
    let (sum, count) = values.fold((0.0, 0u32), |(sum, count), v| (sum + v, count + 1));
    (count > 0).then(|| sum / f64::from(count))
}

/// Round via decimal formatting, so ties resolve on the exact binary value.
fn round_to(value: f64, decimals: usize) -> f64 {
    format!("{value:.decimals$}").parse().unwrap_or(value)
}

pub fn letter_grade(score: f64) -> &'static str {
    const GRADES: [(f64, &str); 12] = [
        (93.0, "A+"),
        (87.0, "A"),
        (80.0, "A-"),
        (74.0, "B+"),
        (67.0, "B"),
        (60.0, "B-"),
        (54.0, "C+"),
        (47.0, "C"),
        (40.0, "C-"),
        (34.0, "D+"),
        (27.0, "D"),
        (20.0, "D-"),
    ];
    GRADES
        .iter()
        .find(|(min, _)| score >= *min)
        .map_or("F", |(_, grade)| grade)
}

/// Rows for one sheet of `prediction_score.xlsx`. The "In Range" values and column names
/// are also read back by `ml/calibration.py`.
pub fn sheet_rows(report: &ScoreReport) -> Value {
    let yes_no = |b: bool| if b { "Yes" } else { "No" };
    report
        .rows
        .iter()
        .map(|row| {
            let p = &row.prediction;
            let (actual, error, in_range, direction) = match &row.outcome {
                Some(o) => (
                    json!(round_to(o.actual, 2)),
                    json!(round_to(o.error_pct, 2)),
                    yes_no(o.in_range),
                    o.direction_correct.map_or("N/A", yes_no),
                ),
                None => {
                    let label = if row.is_weekend() {
                        "Not Available"
                    } else {
                        "Pending"
                    };
                    (json!(label), json!("—"), "—", "—")
                }
            };
            json!({
                "Prediction Date": row.date_label(),
                "Predicted Close": round_to(p.avg, 2),
                "Best Case": round_to(p.best, 2),
                "Worst Case": round_to(p.worst, 2),
                "Actual Close": actual,
                "Error %": error,
                "In Range": in_range,
                "Direction Correct": direction,
            })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn day(d: u32) -> NaiveDate {
        NaiveDate::from_ymd_opt(2026, 5, d).unwrap()
    }

    fn entry(d: u32, hour: u32, avg: f64, best: f64, worst: f64) -> HistoryEntry {
        HistoryEntry {
            date: day(d).and_hms_opt(hour, 0, 0).unwrap(),
            avg,
            best,
            worst,
        }
    }

    #[test]
    fn merge_keeps_latest_source_per_day_in_date_order() {
        let excel = [entry(5, 9, 1.0, 1.0, 1.0), entry(4, 9, 2.0, 2.0, 2.0)];
        let memory = [entry(5, 12, 3.0, 3.0, 3.0)];
        let merged = merge_history([&excel[..], &memory[..]]);
        assert_eq!(
            merged,
            [entry(4, 9, 2.0, 2.0, 2.0), entry(5, 12, 3.0, 3.0, 3.0)]
        );
    }

    #[test]
    fn scores_matched_predictions() {
        // Mon 4th: up called correctly, in range, 1% off. Tue 5th: wrong direction, out of range.
        let history = [
            entry(4, 9, 101.0, 103.0, 99.0),
            entry(5, 9, 102.0, 103.0, 101.0),
        ];
        let closes = [(day(1), 99.0), (day(4), 100.0), (day(5), 98.0)];
        let report = score("SPY", &history, &closes, day(6));

        assert_eq!(report.matched, 2);
        let first = report.rows[0].outcome.as_ref().unwrap();
        assert!((first.error_pct - 1.0).abs() < 1e-6);
        assert!(first.in_range);
        assert_eq!(first.direction_correct, Some(true));
        let second = report.rows[1].outcome.as_ref().unwrap();
        assert!(!second.in_range);
        assert_eq!(second.direction_correct, Some(false));

        let totals = report.totals.unwrap();
        assert_eq!(
            (totals.direction_accuracy, totals.range_accuracy),
            (0.5, 0.5)
        );
        let mean_error = (1.0 + 4.0 / 98.0 * 100.0) / 2.0;
        let expected = 50.0 * f64::exp(-0.15 * mean_error) + 15.0 + 10.0;
        assert!((totals.score - expected).abs() <= 0.05);
    }

    #[test]
    fn todays_close_is_not_final() {
        let report = score(
            "SPY",
            &[entry(5, 9, 1.0, 1.0, 1.0)],
            &[(day(5), 1.0)],
            day(5),
        );
        assert_eq!(report.matched, 0);
        assert!(report.totals.is_none());
        assert_eq!(sheet_rows(&report)[0]["Actual Close"], "Pending");
    }

    #[test]
    fn weekend_predictions_are_not_available() {
        let report = score("SPY", &[entry(2, 9, 1.0, 1.0, 1.0)], &[], day(5));
        assert_eq!(sheet_rows(&report)[0]["Actual Close"], "Not Available");
    }

    #[test]
    fn grades() {
        assert_eq!(letter_grade(93.0), "A+");
        assert_eq!(letter_grade(52.6), "C");
        assert_eq!(letter_grade(19.9), "F");
    }
}
