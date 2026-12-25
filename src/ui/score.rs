//! Prediction score window.

use eframe::egui::{
    CentralPanel, Color32, Context, Frame, Grid, Margin, Panel, Rect, RichText, Sense, Ui,
    ViewportBuilder, ViewportId, vec2,
};

use super::theme::{self, Col, RangeStrip};
use crate::scoring::{ScoreReport, ScoreRow, Totals, letter_grade};

const COLUMNS: [Col; 7] = [
    Col::text("Predicted on", 136.0),
    Col::number("Predicted", 88.0),
    Col::rest("Range and actual close"),
    Col::number("Actual", 88.0),
    Col::number("Error", 72.0),
    Col::text("In range", 76.0),
    Col::text("Direction", 80.0),
];
const MIN_SCALE: f64 = 0.02;
const MAX_SCALE: f64 = 0.10;

/// Show the report in its own window; returns whether the user closed it.
pub fn show(ctx: &Context, report: &ScoreReport) -> bool {
    let builder = ViewportBuilder::default()
        .with_title(format!("{} — Prediction Score", report.symbol))
        .with_inner_size([940.0, 660.0]);
    ctx.show_viewport_immediate(ViewportId::from_hash_of("score"), builder, |ui, _| {
        Panel::top("score_summary")
            .frame(
                Frame::new()
                    .fill(theme::GROUND)
                    .inner_margin(Margin::same(20)),
            )
            .show(ui, |ui| summary(ui, report));
        Panel::bottom("score_footer")
            .frame(
                Frame::new()
                    .fill(Color32::WHITE)
                    .inner_margin(Margin::symmetric(16, 10)),
            )
            .show(ui, |ui| {
                ui.label(theme::muted(
                    "The band runs from worst to best case, the dot is the forecast and the dark \
                     mark the actual close. Days without trading are not scored.",
                ));
            });
        CentralPanel::default()
            .frame(
                Frame::new()
                    .fill(Color32::WHITE)
                    .inner_margin(Margin::symmetric(10, 4)),
            )
            .show(ui, |ui| breakdown(ui, report));
        ui.ctx().input(|i| i.viewport().close_requested())
    })
}

fn summary(ui: &mut Ui, report: &ScoreReport) {
    let Some(totals) = &report.totals else {
        ui.label(theme::semibold(
            format!("{} has no score yet", report.symbol),
            24.0,
        ));
        ui.label(theme::muted(
            "A forecast is scored once its trading day has closed.",
        ));
        return;
    };
    let color = match totals.score {
        80.0.. => theme::UP,
        50.0.. => theme::FORECAST,
        _ => theme::DOWN,
    };
    ui.horizontal(|ui| {
        ui.vertical(|ui| {
            ui.set_width(260.0);
            ui.label(theme::semibold(&report.symbol, 18.0));
            ui.horizontal(|ui| {
                ui.label(theme::semibold(letter_grade(totals.score), 52.0).color(color));
                ui.label(theme::muted(format!("{:.1} out of 100", totals.score)).size(16.0));
            });
            let (matched, all) = (report.matched, report.rows.len());
            ui.label(theme::muted(format!(
                "Based on {matched} of {all} predictions"
            )));
        });
        ui.vertical(|ui| components(ui, totals));
    });
}

fn components(ui: &mut Ui, totals: &Totals) {
    let direction = totals.direction_accuracy * 100.0;
    let range = totals.range_accuracy * 100.0;
    let rows = [
        (
            "Price closeness",
            "50%",
            totals.price_score,
            format!("Off by {:.2}% on average", totals.mean_error_pct),
        ),
        (
            "Direction",
            "30%",
            direction,
            format!("{direction:.1}% of moves called correctly"),
        ),
        (
            "Within range",
            "20%",
            range,
            format!("{range:.1}% of closes inside the band"),
        ),
    ];
    Grid::new("components")
        .num_columns(4)
        .spacing([20.0, 10.0])
        .show(ui, |ui| {
            for (name, weight, score, detail) in rows {
                ui.label(theme::semibold(name, 14.0));
                ui.label(theme::muted(format!("{weight} of score")));
                meter(ui, score / 100.0);
                ui.label(detail);
                ui.end_row();
            }
        });
}

fn meter(ui: &mut Ui, fraction: f64) {
    let (rect, _) = ui.allocate_exact_size(vec2(140.0, 8.0), Sense::hover());
    ui.painter().rect_filled(rect, 2.0, theme::LINE);
    let filled = vec2(
        rect.width() * fraction.clamp(0.0, 1.0) as f32,
        rect.height(),
    );
    ui.painter()
        .rect_filled(Rect::from_min_size(rect.min, filled), 2.0, theme::PETROL);
}

fn breakdown(ui: &mut Ui, report: &ScoreReport) {
    let scale = report
        .rows
        .iter()
        .flat_map(|r| {
            let p = &r.prediction;
            [
                Some(p.worst),
                Some(p.best),
                r.outcome.as_ref().map(|o| o.actual),
            ]
            .into_iter()
            .flatten()
            .map(|v| (v / p.avg - 1.0).abs())
        })
        .fold(MIN_SCALE, f64::max)
        .min(MAX_SCALE);

    theme::table(ui, &COLUMNS, 32.0, report.rows.len(), |row| {
        let entry = &report.rows[report.rows.len() - 1 - row.index()];
        let p = &entry.prediction;
        row.cell(entry.date_label());
        row.cell(theme::money(p.avg));
        row.widget(|ui| {
            range_strip(entry, scale).show(ui).on_hover_text(format!(
                "Best {}\nWorst {}",
                theme::money(p.best),
                theme::money(p.worst)
            ));
        });
        if let Some(o) = &entry.outcome {
            row.cell(theme::money(o.actual));
            row.cell(format!("{:.2}%", o.error_pct));
            row.cell(verdict(o.in_range, "Yes", "No"));
            match o.direction_correct {
                Some(correct) => row.cell(verdict(correct, "Right", "Wrong")),
                None => row.cell(theme::muted("Unknown")),
            }
        } else {
            row.cell(theme::muted(if entry.is_weekend() {
                "No trading"
            } else {
                "Pending"
            }));
            (0..3).for_each(|_| row.cell(""));
        }
    });
}

fn range_strip(row: &ScoreRow, scale: f64) -> RangeStrip {
    let p = &row.prediction;
    RangeStrip {
        worst: p.worst / p.avg - 1.0,
        best: p.best / p.avg - 1.0,
        avg: 0.0,
        actual: row.outcome.as_ref().map(|o| o.actual / p.avg - 1.0),
        scale,
    }
}

fn verdict(good: bool, yes: &str, no: &str) -> RichText {
    let (text, color) = if good {
        (yes, theme::UP)
    } else {
        (no, theme::DOWN)
    };
    RichText::new(text).color(color)
}
