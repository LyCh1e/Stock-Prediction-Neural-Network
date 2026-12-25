//! Stocks tab: add and remove symbols, start jobs, and compare tomorrow's forecasts.

use std::collections::BTreeSet;

use eframe::egui::{
    CentralPanel, Color32, DragValue, Frame, Key, Margin, Panel, RichText, ScrollArea, TextEdit, Ui,
};

use super::{
    Action,
    theme::{self, Col, RangeStrip},
};
use crate::{
    engine::Command,
    model::{Learning, Prediction, Settings, State, Stock, StockStatus},
};

const COLUMNS: [Col; 10] = [
    Col::text("Symbol", 84.0),
    Col::number("Price", 92.0),
    Col::text("Last 6 months", 120.0),
    Col::rest("Next-day range"),
    Col::number("Forecast", 88.0),
    Col::text("Signal", 112.0),
    Col::text("Sentiment", 116.0),
    Col::number("Confidence", 92.0),
    Col::number("Error", 72.0),
    Col::text("Status", 110.0),
];

/// The range strips share one scale so rows can be compared, within these limits.
const MIN_SCALE: f64 = 0.02;
const MAX_SCALE: f64 = 0.20;

#[derive(Default)]
pub struct StockTab {
    symbol: String,
    settings: Settings,
    filter: String,
    selected: BTreeSet<String>,
}

impl StockTab {
    pub fn show(&mut self, ui: &mut Ui, state: &State, actions: &mut Vec<Action>) {
        self.selected.retain(|symbol| state.stock(symbol).is_some());

        Panel::top("stock_add")
            .frame(
                Frame::new()
                    .fill(theme::GROUND)
                    .inner_margin(Margin::symmetric(16, 10)),
            )
            .show(ui, |ui| self.add_form(ui, actions));
        Panel::bottom("stock_log")
            .frame(
                Frame::new()
                    .fill(theme::GROUND)
                    .inner_margin(Margin::symmetric(16, 10)),
            )
            .show(ui, |ui| activity(ui, state));
        Panel::bottom("stock_actions")
            .frame(
                Frame::new()
                    .fill(Color32::WHITE)
                    .inner_margin(Margin::symmetric(16, 10)),
            )
            .show(ui, |ui| self.buttons(ui, state, actions));
        CentralPanel::default()
            .frame(
                Frame::new()
                    .fill(Color32::WHITE)
                    .inner_margin(Margin::symmetric(6, 4)),
            )
            .show(ui, |ui| {
                if state.stocks.is_empty() {
                    ui.add_space(80.0);
                    ui.vertical_centered(|ui| {
                        ui.heading("No stocks yet");
                        ui.label(theme::muted("Add a symbol above to train its first model."));
                    });
                } else {
                    self.stock_table(ui, &state.stocks);
                }
            });
    }

    fn add_form(&mut self, ui: &mut Ui, actions: &mut Vec<Action>) {
        ui.horizontal(|ui| {
            let symbol = ui.add(
                TextEdit::singleline(&mut self.symbol)
                    .hint_text("Symbol, e.g. AAPL")
                    .desired_width(140.0)
                    .margin(Margin::symmetric(8, 6)),
            );
            ui.add_space(8.0);
            let label = ui.label("Lookback:");
            let lookback = DragValue::new(&mut self.settings.lookback);
            theme::typed(ui, lookback.range(5..=30)).labelled_by(label.id);
            ui.label("days");
            ui.add_space(8.0);
            let label = ui.label("Epochs:");
            let epochs = DragValue::new(&mut self.settings.epochs);
            theme::typed(ui, epochs.range(50..=500)).labelled_by(label.id);
            ui.add_space(8.0);
            let label = ui.label("Target accuracy:");
            ui.label("±");
            theme::typed(ui, theme::target_field(&mut self.settings.target))
                .labelled_by(label.id)
                .on_hover_text(theme::TARGET_MEANING);
            ui.label("%");
            ui.add_space(8.0);

            let entered = self.symbol.trim().to_uppercase();
            let submitted = symbol.lost_focus() && ui.input(|i| i.key_pressed(Key::Enter));
            let add = ui.add_enabled(!entered.is_empty(), theme::primary_button("Add and train"));
            if (add.clicked() || submitted) && !entered.is_empty() {
                self.symbol.clear();
                actions.push(Action::Engine(Command::Add {
                    symbol: entered,
                    settings: self.settings,
                }));
            }
            theme::right_aligned(ui, |ui| theme::filter_box(ui, &mut self.filter));
        });
    }

    fn stock_table(&mut self, ui: &mut Ui, stocks: &[Stock]) {
        let visible: Vec<&Stock> = stocks
            .iter()
            .filter(|s| theme::matches_filter(&s.symbol, &self.filter))
            .collect();
        let scale = visible
            .iter()
            .filter_map(|s| s.prediction.as_ref())
            .flat_map(|p| [p.worst, p.best].map(|v| relative(p, v).abs()))
            .fold(MIN_SCALE, f64::max)
            .min(MAX_SCALE);
        let extend = ui.input(|i| i.modifiers.command || i.modifiers.shift);

        theme::table(ui, &COLUMNS, 42.0, visible.len(), |row| {
            let stock = visible[row.index()];
            row.select(self.selected.contains(&stock.symbol));

            row.cell(theme::semibold(&stock.symbol, 15.0));
            if let Some(p) = &stock.prediction {
                row.cell(theme::money(p.current_price));
                row.widget(|ui| {
                    let closes: Vec<f64> = stock.closes.iter().map(|(_, close)| *close).collect();
                    theme::sparkline(ui, &closes);
                });
                row.widget(|ui| {
                    range_strip(p, scale)
                        .show(ui)
                        .on_hover_text(explain_range(p));
                });
                let change = relative(p, p.avg);
                let color = if change >= 0.0 {
                    theme::UP
                } else {
                    theme::DOWN
                };
                row.cell(RichText::new(theme::percent_change(change)).color(color));
                row.cell(signal(&p.recommendation));
                row.cell(p.sentiment.replace("Very B", "Very b"));
                row.cell(format!("{:.0}%", p.confidence * 100.0));
                row.widget(|ui| {
                    let reached = p.learning == Learning::Reached;
                    let color = if reached { theme::UP } else { theme::MUTED };
                    let text = RichText::new(format!("{:.2}%", p.error * 100.0)).color(color);
                    ui.add(eframe::egui::Label::new(text).selectable(false))
                        .on_hover_text(theme::explain_error(p, stock.settings.target));
                });
            } else {
                (0..8).for_each(|_| row.cell(""));
            }
            row.widget(|ui| status(ui, &stock.status));

            if row.response().clicked() {
                let was_selected = self.selected.contains(&stock.symbol);
                if !extend {
                    self.selected.clear();
                }
                if was_selected {
                    self.selected.remove(&stock.symbol);
                } else {
                    self.selected.insert(stock.symbol.clone());
                }
            }
        });
    }

    /// Actions on the selected stock on the left, on all stocks on the right.
    fn buttons(&self, ui: &mut Ui, state: &State, actions: &mut Vec<Action>) {
        ui.horizontal(|ui| {
            let first = self.selected.first();
            ui.add_enabled_ui(first.is_some(), |ui| {
                let chart = ui.button("Show chart").clicked();
                let score = ui.button("View score").clicked();
                let remove = ui.button("Remove").clicked();
                if let Some(symbol) = first {
                    if chart {
                        actions.push(Action::ShowChart(symbol.clone()));
                    }
                    if score {
                        actions.push(Action::Engine(Command::ViewScore(symbol.clone())));
                    }
                    if remove {
                        let selected = self.selected.iter().cloned().collect();
                        actions.push(Action::ConfirmRemove(selected));
                    }
                }
            });
            if first.is_none() {
                ui.label(theme::muted("Select a stock to see its chart and score"));
            }

            theme::right_aligned(ui, |ui| {
                let tracking = !state.stocks.is_empty();
                let predicted = state.stocks.iter().any(|s| s.prediction.is_some());
                let buttons = [
                    ("Export scores", tracking, Command::ExportScores),
                    ("Export predictions", predicted, Command::ExportPredictions),
                    ("Refresh prices", tracking, Command::RefreshData),
                    ("Update all", tracking, Command::UpdateAll),
                    ("Predict all", tracking, Command::PredictAll),
                ];
                for (text, enabled, command) in buttons {
                    let button = ui.add_enabled(enabled, eframe::egui::Button::new(text));
                    if button.on_hover_text(explain(&command)).clicked() {
                        actions.push(Action::Engine(command));
                    }
                }
            });
        });
    }
}

fn explain(command: &Command) -> &'static str {
    match command {
        Command::PredictAll => "Fetch prices and forecast the next day for every stock",
        Command::UpdateAll => "Train every model on the latest days, then forecast",
        Command::RefreshData => "Fetch prices and save them to spreadsheets/stock_data.xlsx",
        Command::ExportPredictions => {
            "Append the current forecasts to spreadsheets/stock_predictions.xlsx"
        }
        Command::ExportScores => {
            "Write the accuracy of all past forecasts to spreadsheets/prediction_score.xlsx"
        }
        _ => "",
    }
}

/// `value` as a fraction above or below the current price.
fn relative(p: &Prediction, value: f64) -> f64 {
    (value - p.current_price) / p.current_price
}

fn explain_range(p: &Prediction) -> String {
    let mut text = format!(
        "Best {}\nAverage {}\nWorst {}",
        theme::money(p.best),
        theme::money(p.avg),
        theme::money(p.worst)
    );
    if let Some(score) = p.strategy_score {
        text += &format!(
            "\n\nNeural network alone {}\nStrategies {:+.0}% (−100% sell, +100% buy)",
            theme::money(p.network),
            score * 100.0
        );
    }
    text
}

fn range_strip(p: &Prediction, scale: f64) -> RangeStrip {
    RangeStrip {
        worst: relative(p, p.worst),
        best: relative(p, p.best),
        avg: relative(p, p.avg),
        actual: None,
        scale,
    }
}

fn activity(ui: &mut Ui, state: &State) {
    ui.horizontal(|ui| {
        ui.label(theme::semibold("Activity", 14.0));
        ui.label(theme::muted(&state.status));
        theme::right_aligned(ui, |ui| {
            if let Some(pull) = &state.last_pull {
                let time = pull.time.format("%H:%M:%S");
                if pull.ok {
                    ui.label(theme::muted(format!("{} updated at {time}", pull.symbol)));
                    theme::dot(ui, theme::UP);
                } else {
                    let text = format!("{} update failed at {time}", pull.symbol);
                    ui.label(RichText::new(text).color(theme::DOWN));
                    theme::dot(ui, theme::DOWN);
                }
            }
        });
    });
    ScrollArea::vertical()
        .max_height(104.0)
        .min_scrolled_height(104.0)
        .auto_shrink(false)
        .stick_to_bottom(true)
        .show(ui, |ui| {
            ui.spacing_mut().item_spacing.y = 2.0;
            for line in &state.log {
                ui.label(theme::muted(line).size(13.0));
            }
        });
}

fn status(ui: &mut Ui, status: &StockStatus) {
    ui.spacing_mut().item_spacing.x = 6.0;
    let (color, text) = match status {
        StockStatus::Training => (theme::FORECAST, "Training"),
        StockStatus::Ready => (theme::UP, "Ready"),
        StockStatus::Error(_) => (theme::DOWN, "Failed"),
    };
    theme::dot(ui, color);
    let label = ui.add(eframe::egui::Label::new(text).selectable(false));
    if let StockStatus::Error(err) = status {
        label.on_hover_text(err);
    }
}

fn signal(signal: &str) -> RichText {
    let (text, color) = match signal {
        "STRONG BUY" => ("Strong buy", theme::UP),
        "BUY" => ("Buy", theme::UP),
        "SELL" => ("Sell", theme::DOWN),
        "STRONG SELL" => ("Strong sell", theme::DOWN),
        _ => ("Hold", theme::MUTED),
    };
    theme::semibold(text, 14.0).color(color)
}
