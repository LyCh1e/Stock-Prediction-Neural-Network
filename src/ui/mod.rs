//! egui front end. Views render the engine's [`State`] and answer with [`Command`]s.

mod chart;
mod edit_tab;
mod score;
mod startup;
mod stock_tab;
mod strategy_tab;
pub mod theme;

use std::{collections::VecDeque, path::PathBuf};

use chrono::Utc;
use eframe::egui::{
    self, Color32, Context, Frame, Id, Margin, Modal, Panel, RichText, Role, Sense, TextStyle, Ui,
    WidgetInfo, vec2,
};

use crate::{
    engine::{Command, Handle},
    market::Session,
    model::{Dialog, Phase, State},
};

const HEADER_HEIGHT: f32 = 48.0;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Tab {
    Stocks,
    Strategies,
    EditModel,
}

/// What a view asks the application to do.
pub enum Action {
    Engine(Command),
    ShowChart(String),
    ConfirmRemove(Vec<String>),
    Notify(Dialog),
}

pub struct App {
    engine: Handle,
    tab: Tab,
    stock_tab: stock_tab::StockTab,
    strategy_tab: strategy_tab::StrategyTab,
    edit_tab: edit_tab::EditTab,
    charts: chart::ChartWindows,
    dialogs: VecDeque<Dialog>,
    confirm_remove: Option<Vec<String>>,
}

impl App {
    pub fn new(engine: Handle, project_dir: PathBuf) -> Self {
        let charts = chart::ChartWindows::new(engine.shared(), project_dir.join("charts"));
        Self {
            engine,
            tab: Tab::Stocks,
            stock_tab: stock_tab::StockTab::default(),
            strategy_tab: strategy_tab::StrategyTab::default(),
            edit_tab: edit_tab::EditTab::default(),
            charts,
            dialogs: VecDeque::new(),
            confirm_remove: None,
        }
    }

    fn main_view(&mut self, ui: &mut Ui, state: &mut State, actions: &mut Vec<Action>) {
        Panel::top("header")
            .show_separator_line(false)
            .frame(
                Frame::new()
                    .fill(theme::PETROL)
                    .inner_margin(Margin::symmetric(16, 0)),
            )
            .show(ui, |ui| self.header(ui));
        match self.tab {
            Tab::Stocks => self.stock_tab.show(ui, state, actions),
            Tab::Strategies => self.strategy_tab.show(ui, state, actions),
            Tab::EditModel => self.edit_tab.show(ui, state, actions),
        }
        if state
            .score
            .as_ref()
            .is_some_and(|report| score::show(ui.ctx(), report))
        {
            state.score = None;
        }
    }

    fn header(&mut self, ui: &mut Ui) {
        ui.horizontal(|ui| {
            ui.set_height(HEADER_HEIGHT);
            ui.label(theme::semibold("Stock Price Predictor", 17.0).color(Color32::WHITE));
            ui.add_space(24.0);
            for (tab, title) in [
                (Tab::Stocks, "Stocks"),
                (Tab::Strategies, "Strategies"),
                (Tab::EditModel, "Model settings"),
            ] {
                if tab_button(ui, title, self.tab == tab) {
                    self.strategy_tab.refresh();
                    self.tab = tab;
                }
            }
            theme::right_aligned(ui, |ui| {
                let session = Session::at(Utc::now());
                ui.label(
                    RichText::new(format!("US market: {}", session.label())).color(Color32::WHITE),
                );
                theme::dot(ui, session_color(session));
            });
        });
    }

    fn apply(&mut self, ctx: &Context, action: Action) {
        match action {
            Action::Engine(command) => self.engine.send(command),
            Action::ShowChart(symbol) => self.charts.open(ctx, symbol),
            Action::ConfirmRemove(symbols) => self.confirm_remove = Some(symbols),
            Action::Notify(dialog) => self.dialogs.push_back(dialog),
        }
    }

    fn show_dialogs(&mut self, ctx: &Context) {
        if let Some(symbols) = &self.confirm_remove {
            let modal = dialog("confirm").show(ctx, |ui| {
                ui.set_width(380.0);
                ui.heading(format!("Remove {}?", symbols.join(", ")));
                ui.label(theme::muted(
                    "Tracking stops. The trained model and past predictions stay on disk.",
                ));
                ui.add_space(8.0);
                dialog_buttons(ui, |ui| {
                    let remove = ui.add(theme::primary_button("Remove")).clicked();
                    (remove, ui.button("Cancel").clicked())
                })
            });
            let (remove, cancel) = modal.inner;
            if remove {
                self.engine.send(Command::Remove(symbols.clone()));
            }
            if remove || cancel || modal.should_close() {
                self.confirm_remove = None;
            }
        } else if let Some(message) = self.dialogs.front() {
            let modal = dialog("message").show(ctx, |ui| {
                ui.set_width(380.0);
                ui.heading(&message.title);
                ui.label(&message.text);
                ui.add_space(8.0);
                dialog_buttons(ui, |ui| ui.add(theme::primary_button("OK")).clicked())
            });
            if modal.inner || modal.should_close() {
                self.dialogs.pop_front();
            }
        }
    }
}

fn dialog(id: &str) -> Modal {
    Modal::new(Id::unique(id)).frame(
        Frame::new()
            .fill(Color32::WHITE)
            .corner_radius(6)
            .inner_margin(Margin::same(20)),
    )
}

/// Buttons at the bottom right of a dialog, laid out from the right.
fn dialog_buttons<R>(ui: &mut Ui, add_buttons: impl FnOnce(&mut Ui) -> R) -> R {
    ui.horizontal(|ui| theme::right_aligned(ui, add_buttons))
        .inner
}

/// Header tab; the selected one is underlined on the header's bottom edge.
fn tab_button(ui: &mut Ui, title: &str, selected: bool) -> bool {
    let font = TextStyle::Body.resolve(ui.style());
    let galley = ui
        .painter()
        .layout_no_wrap(title.to_owned(), font, Color32::PLACEHOLDER);
    let size = vec2(galley.size().x + 24.0, HEADER_HEIGHT);
    let (rect, response) = ui.allocate_exact_size(size, Sense::click());
    response.widget_info(|| WidgetInfo::selected(Role::Tab, ui.is_enabled(), selected, title));

    let lit = selected || response.hovered() || response.has_focus();
    let color = if lit {
        Color32::WHITE
    } else {
        theme::ON_PETROL
    };
    let position = rect.center() - galley.size() / 2.0;
    ui.painter().galley(position, galley, color);
    if selected || response.has_focus() {
        let underline = rect.with_min_y(rect.bottom() - 3.0);
        ui.painter().rect_filled(underline, 0.0, Color32::WHITE);
    }
    response.clicked()
}

fn session_color(session: Session) -> Color32 {
    match session {
        Session::Open => Color32::from_rgb(0x6f, 0xd3, 0x9c),
        Session::PreMarket | Session::AfterHours => Color32::from_rgb(0xf0, 0xb8, 0x5c),
        Session::Closed | Session::Weekend => theme::ON_PETROL,
    }
}

impl eframe::App for App {
    fn ui(&mut self, ui: &mut Ui, _frame: &mut eframe::Frame) {
        let mut actions = Vec::new();
        {
            // Held only while laying out this frame; the engine never blocks with it locked.
            let state_handle = self.engine.shared();
            let mut state = state_handle.lock().expect("engine thread panicked");
            self.dialogs.append(&mut state.dialogs);
            if let Phase::Startup {
                packages,
                files,
                error,
                unpacking,
            } = &state.phase
            {
                let error = error.as_deref();
                startup::show(ui, packages, files, error, *unpacking, &mut actions);
            } else {
                self.main_view(ui, &mut state, &mut actions);
            }
        }
        for action in actions {
            self.apply(ui.ctx(), action);
        }
        self.charts.show(ui.ctx());
        self.show_dialogs(ui.ctx());
        // The market session changes without any input or engine activity.
        ui.ctx()
            .request_repaint_after(std::time::Duration::from_secs(30));
    }

    fn clear_color(&self, visuals: &egui::Visuals) -> [f32; 4] {
        visuals.panel_fill.to_normalized_gamma_f32()
    }
}
