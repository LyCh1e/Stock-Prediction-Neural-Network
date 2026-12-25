//! Startup screen: dependency and data-file checks, and any error that stops the app.

use eframe::egui::{CentralPanel, Frame, RichText, Spinner, Ui, vec2};

use super::{Action, theme};
use crate::{
    engine::Command,
    model::{CheckItem, CheckState},
};

pub fn show(
    ui: &mut Ui,
    packages: &[CheckItem],
    files: &[CheckItem],
    error: Option<&str>,
    unpacking: bool,
    actions: &mut Vec<Action>,
) {
    CentralPanel::default()
        .frame(Frame::new().fill(theme::GROUND))
        .show(ui, |ui| {
            let width = 560.0_f32.min(ui.available_width() - 48.0);
            let left = (ui.available_width() - width) / 2.0;
            ui.add_space(ui.available_height() * 0.18);
            ui.horizontal_top(|ui| {
                ui.add_space(left);
                ui.vertical(|ui| {
                    ui.set_width(width);
                    ui.label(theme::semibold("Stock Price Predictor", 30.0).color(theme::PETROL));
                    if let Some(error) = error {
                        ui.add_space(4.0);
                        ui.label(RichText::new(error).size(16.0).color(theme::DOWN));
                        ui.add_space(4.0);
                        if ui.add(theme::primary_button("Restart")).clicked() {
                            actions.push(Action::Engine(Command::Restart));
                        }
                    } else {
                        ui.horizontal(|ui| {
                            ui.add(Spinner::new().size(16.0).color(theme::PETROL));
                            ui.label(theme::muted(if unpacking {
                                "Setting up for the first start. This can take a minute."
                            } else if packages.is_empty() {
                                "Checking Python packages"
                            } else {
                                "Checking data files"
                            }));
                        });
                    }
                    ui.add_space(20.0);
                    ui.horizontal_top(|ui| {
                        ui.spacing_mut().item_spacing = vec2(48.0, 6.0);
                        checks(ui, "Python packages", packages);
                        checks(ui, "Data files", files);
                    });
                });
            });
        });
}

fn checks(ui: &mut Ui, title: &str, items: &[CheckItem]) {
    if items.is_empty() {
        return;
    }
    ui.vertical(|ui| {
        ui.label(theme::semibold(title, 14.0));
        for item in items {
            let (color, note) = match item.state {
                CheckState::Ok => (theme::UP, ""),
                CheckState::New => (theme::PETROL, "created"),
                CheckState::Error => (theme::DOWN, "missing or unreadable"),
            };
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 8.0;
                theme::dot(ui, color);
                ui.label(&item.name);
                ui.label(RichText::new(note).color(color));
            });
        }
    });
}
