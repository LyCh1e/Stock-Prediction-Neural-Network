//! Model settings tab: per-stock target error, network size and training settings.

use eframe::egui::{
    CentralPanel, Color32, DragValue, Frame, Margin, Panel, ScrollArea, Slider, Ui,
};

use super::{
    Action,
    theme::{self, Col},
};
use crate::{
    engine::Command,
    model::{Dialog, MAX_TARGET, Settings, State},
};

const COLUMNS: [Col; 7] = [
    Col::text("Symbol", 100.0),
    Col::number("Target accuracy", 120.0),
    Col::number("Error", 90.0),
    Col::number("Lookback", 100.0),
    Col::number("Epochs", 80.0),
    Col::number("Network", 100.0),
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
            .show(ui, |ui| {
                // Always in view, however long the settings above it get.
                if self.symbol.is_some() {
                    Panel::bottom("edit_save")
                        .frame(Frame::new().inner_margin(Margin {
                            top: 12,
                            ..Margin::ZERO
                        }))
                        .show(ui, |ui| self.save_button(ui, actions));
                }
                ScrollArea::vertical().show(ui, |ui| self.form(ui, state, actions));
            });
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
            row.cell(format!("±{:.2}%", stock.settings.target));
            if let Some(p) = &stock.prediction {
                row.cell(format!("{:.2}%", p.error * 100.0));
            } else {
                row.cell("");
            }
            row.cell(format!("{} days", stock.settings.lookback));
            row.cell(stock.settings.epochs.to_string());
            row.cell(format!(
                "{} × {}",
                stock.settings.layers, stock.settings.nodes
            ));
            row.cell("");
            if row.response().clicked() {
                self.symbol = Some(stock.symbol.clone());
                self.settings = stock.settings;
            }
        });
    }

    fn save_button(&self, ui: &mut Ui, actions: &mut Vec<Action>) {
        let Some(symbol) = self.symbol.clone() else {
            return;
        };
        if ui.add(theme::primary_button("Save changes")).clicked() {
            let text = format!("{symbol} is now training with these settings.");
            let settings = self.settings;
            actions.push(Action::Engine(Command::UpdateSettings { symbol, settings }));
            actions.push(Action::Notify(Dialog::new("Changes saved", text)));
        }
    }

    fn form(&mut self, ui: &mut Ui, state: &State, actions: &mut Vec<Action>) {
        let Some(symbol) = self.symbol.clone() else {
            ui.heading("Model settings");
            ui.label(theme::muted(
                "Select a stock to change how its model is trained.",
            ));
            return;
        };
        ui.label(theme::semibold(&symbol, 24.0));
        ui.add_space(12.0);

        let Settings {
            lookback,
            epochs,
            target,
            layers,
            nodes,
        } = &mut self.settings;
        let label = ui.label(theme::semibold("Target accuracy", 14.0));
        ui.label(theme::muted(theme::TARGET_MEANING));
        ui.horizontal(|ui| {
            ui.scope(|ui| {
                ui.spacing_mut().slider_width = 200.0;
                // The rail takes the fill of idle widgets, which hardly shows here.
                ui.visuals_mut().widgets.inactive.bg_fill = theme::LINE;
                ui.visuals_mut().selection.bg_fill = theme::PETROL;
                // Small targets matter most, so they get most of the slider.
                let slider = Slider::new(target, 0.0..=MAX_TARGET)
                    .logarithmic(true)
                    .smallest_positive(0.01)
                    .step_by(0.01)
                    .show_value(false)
                    .trailing_fill(true);
                ui.add(slider).labelled_by(label.id);
            });
            ui.label("±");
            ui.add_sized([70.0, 32.0], theme::target_field(target))
                .labelled_by(label.id);
            ui.label("%");
        });
        if let Some(p) = state.stock(&symbol).and_then(|s| s.prediction.as_ref()) {
            ui.label(theme::explain_error(
                p,
                state.stock(&symbol).map_or(*target, |s| s.settings.target),
            ));
        }
        if ui.button("Use this target for all stocks").clicked() {
            actions.push(Action::Engine(Command::SetTarget(*target)));
        }
        ui.add_space(16.0);
        setting(
            ui,
            "Lookback",
            "How many past days the model uses to predict the next one.",
            DragValue::new(lookback).range(3..=60),
            "days",
        );
        setting(
            ui,
            "Epochs",
            "How many times it may go over the data without getting closer before it stops.",
            DragValue::new(epochs).range(20..=1000),
            "",
        );
        setting(
            ui,
            "Hidden layers",
            "More layers can learn more complex patterns, but also memorise old prices.",
            DragValue::new(layers).range(1..=4),
            "",
        );
        setting(
            ui,
            "Nodes per layer",
            "Changing the layers or nodes starts the model from scratch.",
            DragValue::new(nodes).range(4..=256),
            "",
        );
    }
}

fn setting(ui: &mut Ui, name: &str, meaning: &str, value: DragValue, unit: &str) {
    let label = ui.label(theme::semibold(name, 14.0));
    ui.label(theme::muted(meaning));
    ui.horizontal(|ui| {
        ui.add_sized([110.0, 32.0], value).labelled_by(label.id);
        ui.label(unit);
    });
    ui.add_space(16.0);
}
