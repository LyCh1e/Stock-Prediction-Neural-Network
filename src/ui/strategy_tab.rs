//! Strategies tab: choose, tune and combine the strategies behind each forecast.

use eframe::egui::{
    Button, CentralPanel, Checkbox, Color32, DragValue, Frame, Label, Margin, Panel, RichText,
    ScrollArea, Slider, Ui, vec2,
};

use super::{
    Action,
    theme::{self, Col},
};
use crate::{
    engine::Command,
    model::State,
    strategies::{Choice, Definition, Evaluation, Mix, Record, Rule},
};

const COLUMNS: [Col; 5] = [
    Col::rest("Strategy"),
    Col::text("Settings", 316.0),
    Col::text("Weight", 74.0),
    Col::text("Today", 82.0),
    Col::text("Past 10 years, next day", 160.0),
];
const ROW_HEIGHT: f32 = 58.0;

#[derive(Default)]
pub struct StrategyTab {
    /// The stock being edited; `None` for the mix shared by all stocks.
    symbol: Option<String>,
    /// Edited copy of the mix; `None` until loaded from the state.
    draft: Option<Mix>,
    own: bool,
    /// The strategy whose research is shown.
    selected: usize,
    /// What the last evaluation was requested for.
    evaluated: Option<(String, Mix)>,
}

impl StrategyTab {
    /// Called whenever the tab is opened, so that signals are not older than the visit.
    pub fn refresh(&mut self) {
        self.evaluated = None;
    }

    pub fn show(&mut self, ui: &mut Ui, state: &State, actions: &mut Vec<Action>) {
        if self
            .symbol
            .as_ref()
            .is_some_and(|symbol| state.stock(symbol).is_none())
        {
            self.select(None);
        }

        Panel::left("strategy_stocks")
            .resizable(false)
            .exact_size(190.0)
            .frame(
                Frame::new()
                    .fill(theme::GROUND)
                    .inner_margin(Margin::symmetric(12, 16)),
            )
            .show(ui, |ui| self.stock_list(ui, state));

        let saved = self.saved(state).clone();
        let was_own = self.is_own(state);
        if self.draft.is_none() {
            self.own = was_own;
        }
        let mut mix = self.draft.take().unwrap_or_else(|| saved.clone());

        Panel::top("strategy_mix")
            .frame(
                Frame::new()
                    .fill(Color32::WHITE)
                    .inner_margin(Margin::symmetric(16, 14)),
            )
            .show(ui, |ui| self.mix_form(ui, state, &mut mix));
        Panel::bottom("strategy_apply")
            .frame(
                Frame::new()
                    .fill(Color32::WHITE)
                    .inner_margin(Margin::symmetric(16, 10)),
            )
            .show(ui, |ui| {
                let changed = mix != saved || self.own != was_own;
                self.apply_bar(ui, state, &mut mix, &saved, changed, actions);
            });
        Panel::bottom("strategy_research")
            .frame(
                Frame::new()
                    .fill(theme::GROUND)
                    .inner_margin(Margin::symmetric(16, 12)),
            )
            .show(ui, |ui| {
                if let Some(definition) = state.catalog.strategies.get(self.selected) {
                    research(ui, definition);
                }
            });
        CentralPanel::default()
            .frame(
                Frame::new()
                    .fill(Color32::WHITE)
                    .inner_margin(Margin::symmetric(6, 0)),
            )
            .show(ui, |ui| self.table(ui, state, &mut mix));

        self.evaluate(ui, &mix, actions);
        self.draft = Some(mix);
    }

    fn select(&mut self, symbol: Option<String>) {
        self.symbol = symbol;
        self.draft = None;
        self.evaluated = None;
    }

    fn is_own(&self, state: &State) -> bool {
        self.symbol
            .as_ref()
            .is_some_and(|symbol| state.strategies.own.contains_key(symbol))
    }

    fn saved<'a>(&self, state: &'a State) -> &'a Mix {
        match &self.symbol {
            Some(symbol) => state.strategies.mix_for(symbol),
            None => &state.strategies.shared,
        }
    }

    /// Whether the mix can be changed here, or is only shown because the stock follows it.
    fn editable(&self) -> bool {
        self.symbol.is_none() || self.own
    }

    fn stock_list(&mut self, ui: &mut Ui, state: &State) {
        let mut clicked = None;
        ScrollArea::vertical().auto_shrink(false).show(ui, |ui| {
            ui.spacing_mut().item_spacing.y = 2.0;
            let all = std::iter::once(None);
            for symbol in all.chain(state.stocks.iter().map(|s| Some(&s.symbol))) {
                let name = symbol.map_or("All stocks", String::as_str);
                let own = symbol.is_some_and(|s| state.strategies.own.contains_key(s));
                let button =
                    Button::selectable(self.symbol.as_ref() == symbol, theme::semibold(name, 14.0))
                        .right_text(theme::muted(if own { "Own mix" } else { "" }).small())
                        .min_size(vec2(ui.available_width(), 34.0));
                if ui.add(button).clicked() {
                    clicked = Some(symbol.cloned());
                }
            }
        });
        if let Some(symbol) = clicked {
            self.select(symbol);
        }
    }

    fn mix_form(&mut self, ui: &mut Ui, state: &State, mix: &mut Mix) {
        ui.horizontal(|ui| {
            let title = self.symbol.as_deref().unwrap_or("All stocks");
            ui.label(theme::semibold(title, 24.0));
            ui.add_space(12.0);
            if self.symbol.is_none() {
                ui.label(theme::muted(
                    "This mix applies to every stock without its own.",
                ));
            } else if ui
                .checkbox(&mut self.own, "Use its own mix")
                .on_hover_text("Otherwise this stock follows the mix for all stocks")
                .changed()
                && !self.own
            {
                *mix = state.strategies.shared.clone();
            }
        });
        ui.add_space(4.0);
        ui.add_enabled_ui(self.editable(), |ui| {
            ui.horizontal(|ui| {
                let label = ui.label("Neural network");
                ui.spacing_mut().slider_width = 200.0;
                ui.scope(|ui| {
                    // The rail takes the fill of idle widgets, which is white on white here.
                    ui.visuals_mut().widgets.inactive.bg_fill = theme::LINE;
                    ui.visuals_mut().selection.bg_fill = theme::PETROL;
                    let slider = Slider::new(&mut mix.influence, 0..=100)
                        .show_value(false)
                        .trailing_fill(true);
                    ui.add(slider).labelled_by(label.id);
                });
                ui.label("Strategies");
                ui.label(theme::semibold(format!("{}%", mix.influence), 14.0));
                ui.add_space(24.0);
                ui.label("Combine by");
                ui.selectable_value(&mut mix.rule, Rule::Average, "Weighted average")
                    .on_hover_text("Strategies without a signal today count as zero");
                ui.selectable_value(&mut mix.rule, Rule::Agreement, "Agreement")
                    .on_hover_text(
                        "A signal only when every strategy that has one points the same way",
                    );
            });
        });
        if self.symbol.is_some() {
            ui.add_space(4.0);
            ui.horizontal(|ui| combined(ui, mix, state.evaluation.as_ref()));
        }
    }

    fn table(&mut self, ui: &mut Ui, state: &State, mix: &mut Mix) {
        let strategies = &state.catalog.strategies;
        let evaluation = state
            .evaluation
            .as_ref()
            .and_then(|e| e.as_ref().ok())
            .filter(|_| self.symbol.is_some());
        let editable = self.editable();
        theme::table(ui, &COLUMNS, ROW_HEIGHT, strategies.len(), |row| {
            let index = row.index();
            let definition = &strategies[index];
            let Some(choice) = mix.strategies.get_mut(&definition.id) else {
                return;
            };
            row.select(self.selected == index);
            row.widget(|ui| name(ui, definition, choice, editable));
            row.widget(|ui| settings(ui, definition, choice, editable));
            row.widget(|ui| {
                let weight = DragValue::new(&mut choice.weight)
                    .range(0.5..=5.0)
                    .speed(0.02)
                    .fixed_decimals(1);
                ui.add_enabled(editable && choice.enabled, weight);
                ui.add_space(4.0);
                ui.label("×");
            });
            let reading = evaluation.and_then(|e| e.readings.get(&definition.id));
            row.cell(match reading {
                Some(reading) => signal(reading.signal),
                None => RichText::new(""),
            });
            row.widget(|ui| {
                if let Some(reading) = reading {
                    record(ui, reading.record);
                }
            });
            if row.response().clicked() {
                self.selected = index;
            }
        });
    }

    fn apply_bar(
        &mut self,
        ui: &mut Ui,
        state: &State,
        mix: &mut Mix,
        saved: &Mix,
        changed: bool,
        actions: &mut Vec<Action>,
    ) {
        ui.horizontal(|ui| {
            let apply = theme::primary_button("Apply to forecasts");
            if ui.add_enabled(changed, apply).clicked() {
                let mix = self.editable().then(|| mix.clone());
                actions.push(Action::Engine(Command::SetStrategies {
                    symbol: self.symbol.clone(),
                    mix,
                }));
            }
            if ui
                .add_enabled(changed, Button::new("Discard changes"))
                .clicked()
            {
                *mix = saved.clone();
                self.own = self.is_own(state);
            }
            if ui
                .add_enabled(self.editable(), Button::new("Restore defaults"))
                .clicked()
            {
                *mix = state.catalog.default_mix.clone();
            }
            let hint = match (&self.symbol, changed) {
                (_, true) => "Not applied yet",
                (None, _) => "Select a stock to see today's signals and past results",
                (Some(_), _) => "",
            };
            ui.label(theme::muted(hint));
        });
    }

    /// Ask for fresh signals once a change is complete, not while a value is being dragged.
    fn evaluate(&mut self, ui: &Ui, mix: &Mix, actions: &mut Vec<Action>) {
        let Some(symbol) = &self.symbol else {
            return;
        };
        let current = self
            .evaluated
            .as_ref()
            .is_some_and(|(s, m)| s == symbol && m == mix);
        if current || ui.input(|i| i.pointer.any_down()) {
            return;
        }
        self.evaluated = Some((symbol.clone(), mix.clone()));
        actions.push(Action::Engine(Command::EvaluateStrategies {
            symbol: symbol.clone(),
            mix: mix.clone(),
        }));
    }
}

fn name(ui: &mut Ui, definition: &Definition, choice: &mut Choice, editable: bool) {
    ui.add_enabled(editable, Checkbox::without_text(&mut choice.enabled));
    ui.vertical(|ui| {
        ui.spacing_mut().item_spacing.y = 1.0;
        ui.add_space(9.0);
        let title = theme::semibold(&definition.name, 14.0);
        let toggle = ui.add(Label::new(title).selectable(false));
        let rule = theme::muted(&definition.rule).size(13.0);
        ui.add(Label::new(rule).selectable(false).truncate());
        toggle.on_hover_text(&definition.kind);
    });
}

fn settings(ui: &mut Ui, definition: &Definition, choice: &mut Choice, editable: bool) {
    ui.spacing_mut().item_spacing.x = 10.0;
    for param in &definition.params {
        let value = choice
            .params
            .entry(param.id.clone())
            .or_insert(param.default);
        ui.vertical(|ui| {
            ui.set_width(94.0);
            ui.spacing_mut().item_spacing.y = 2.0;
            ui.spacing_mut().interact_size.y = 24.0;
            ui.add_space(6.0);
            let label = ui.add(Label::new(theme::muted(&param.label).small()).selectable(false));
            let decimals = match param.step {
                1.0.. => 0,
                0.1.. => 1,
                _ => 2,
            };
            let drag = DragValue::new(value)
                .range(param.min..=param.max)
                .speed(param.step / 4.0)
                .fixed_decimals(decimals);
            if ui
                .add_enabled(editable && choice.enabled, drag)
                .labelled_by(label.id)
                .changed()
            {
                // Dragging moves in fractions; keep what is shown and what is used the same.
                let scale = 10f64.powi(decimals as i32);
                *value = (*value * scale).round() / scale;
            }
        });
    }
}

/// The combined signal and how it did, next to simply holding the stock.
fn combined(ui: &mut Ui, mix: &Mix, evaluation: Option<&Result<Evaluation, String>>) {
    let evaluation = match evaluation {
        Some(Ok(evaluation)) => evaluation,
        Some(Err(err)) => {
            ui.label(RichText::new(err).color(theme::DOWN));
            return;
        }
        None => {
            ui.label(theme::muted("Loading price history…"));
            return;
        }
    };
    if !mix.strategies.values().any(|c| c.enabled) || mix.influence == 0 {
        ui.label(theme::muted(
            "The neural network decides alone. To combine them, switch on a strategy and raise the share of the strategies.",
        ));
        return;
    }
    ui.label("Combined today");
    match evaluation.score {
        Some(score) => {
            let text = match score {
                0.0.. if score > 0.005 => format!("Buy, {:.0}% strength", score * 100.0),
                _ if score < -0.005 => format!("Sell, {:.0}% strength", -score * 100.0),
                _ => "No signal".to_owned(),
            };
            ui.label(theme::semibold(text, 14.0).color(signal_color(score)));
        }
        None => {
            ui.label(theme::muted("Not enough price history"));
        }
    }
    if let Some(record) = evaluation.record {
        ui.add_space(16.0);
        ui.label(theme::muted(format!(
            "Right on {:.0}% of {} days, {} a day. Always holding: {:.0}%, {} a day.",
            record.right * 100.0,
            record.days,
            theme::percent_change(record.gain),
            evaluation.baseline.right * 100.0,
            theme::percent_change(evaluation.baseline.gain),
        )));
    }
}

fn record(ui: &mut Ui, record: Option<Record>) {
    let Some(record) = record else {
        ui.label(theme::muted("No signals"));
        return;
    };
    ui.vertical(|ui| {
        ui.spacing_mut().item_spacing.y = 1.0;
        ui.add_space(10.0);
        let result = format!(
            "{:.0}% right, {}",
            record.right * 100.0,
            theme::percent_change(record.gain)
        );
        ui.add(Label::new(result).selectable(false));
        let days = theme::muted(format!("on {} days", record.days)).size(13.0);
        ui.add(Label::new(days).selectable(false));
    });
}

fn signal(value: Option<f64>) -> RichText {
    let text = match value {
        None => return theme::muted("Too new"),
        Some(v) if v > 0.0 => "Buy",
        Some(v) if v < 0.0 => "Sell",
        Some(_) => return theme::muted("No signal"),
    };
    theme::semibold(text, 14.0).color(signal_color(value.unwrap_or_default()))
}

fn signal_color(score: f64) -> Color32 {
    match score {
        _ if score > 0.005 => theme::UP,
        _ if score < -0.005 => theme::DOWN,
        _ => theme::MUTED,
    }
}

fn research(ui: &mut Ui, definition: &Definition) {
    ui.label(theme::semibold(
        format!("{}: what the research says", definition.name),
        14.0,
    ));
    ui.label(format!("{} {}", definition.rule, definition.evidence));
    ui.label(theme::muted(format!("Arcane-Index: {}", definition.source)).size(12.0));
}
