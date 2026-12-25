//! Model settings tab: per-stock lookback and epochs.

use eframe::egui::{CentralPanel, Color32, DragValue, Frame, Margin, Panel, Ui};

use super::{
    Action,
    theme::{self, Col},
};
use crate::{
    engine::Command,
    model::{Dialog, Settings, State},
};

const COLUMNS: [Col; 4] = [
    Col::text("Symbol", 140.0),
    Col::number("Lookback", 110.0),
    Col::number("Epochs", 110.0),
    Col::rest(""),
];

#[derive(Default)]
pub struct EditTab {
    filter: String,
    symbol: Option<String>,
    settings: Settings,
}

impl EditTab {
    pub fn show(&mut self, ui: &mut Ui, state: &State, actions: &mut Vec<Action>) {
        if self
            .symbol
            .as_ref()
            .is_some_and(|symbol| state.stock(symbol).is_none())
        {
            self.symbol = None;
        }

        Panel::right("edit_form")
            .resizable(false)
            .exact_size(380.0)
            .frame(
                Frame::new()
                    .fill(theme::GROUND)
                    .inner_margin(Margin::same(24)),
            )
            .show(ui, |ui| self.form(ui, actions));
        CentralPanel::default()
            .frame(
                Frame::new()
                    .fill(Color32::WHITE)
                    .inner_margin(Margin::symmetric(6, 10)),
            )
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.add_space(10.0);
                    theme::filter_box(ui, &mut self.filter);
                });
                self.table(ui, state);
            });
    }

    fn table(&mut self, ui: &mut Ui, state: &State) {
        let visible: Vec<_> = state
            .stocks
            .iter()
            .filter(|s| theme::matches_filter(&s.symbol, &self.filter))
            .collect();
        theme::table(ui, &COLUMNS, 36.0, visible.len(), |row| {
            let stock = visible[row.index()];
            row.select(self.symbol.as_ref() == Some(&stock.symbol));
            row.cell(theme::semibold(&stock.symbol, 15.0));
            row.cell(format!("{} days", stock.settings.lookback));
            row.cell(stock.settings.epochs.to_string());
            row.cell("");
            if row.response().clicked() {
                self.symbol = Some(stock.symbol.clone());
                self.settings = stock.settings;
            }
        });
    }

    fn form(&mut self, ui: &mut Ui, actions: &mut Vec<Action>) {
        let Some(symbol) = self.symbol.clone() else {
            ui.heading("Model settings");
            ui.label(theme::muted(
                "Select a stock to change how its model is trained.",
            ));
            return;
        };
        ui.label(theme::semibold(&symbol, 24.0));
        ui.add_space(12.0);

        let Settings { lookback, epochs } = &mut self.settings;
        setting(
            ui,
            "Lookback",
            "How many past days the model uses to predict the next one.",
            DragValue::new(lookback).range(3..=60).suffix(" days"),
        );
        setting(
            ui,
            "Epochs",
            "How many times the model trains over the data.",
            DragValue::new(epochs).range(10..=1000),
        );
        if ui.add(theme::primary_button("Save changes")).clicked() {
            let text = format!(
                "{symbol} now uses a lookback of {lookback} days and {epochs} epochs. \
                 The change applies the next time it trains."
            );
            let settings = self.settings;
            actions.push(Action::Engine(Command::UpdateSettings { symbol, settings }));
            actions.push(Action::Notify(Dialog::new("Changes saved", text)));
        }
    }
}

fn setting(ui: &mut Ui, name: &str, meaning: &str, value: DragValue) {
    let label = ui.label(theme::semibold(name, 14.0));
    ui.label(theme::muted(meaning));
    ui.add_sized([110.0, 32.0], value).labelled_by(label.id);
    ui.add_space(16.0);
}
