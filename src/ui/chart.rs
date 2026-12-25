//! Chart windows: price history and forecast band per symbol.

use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex, MutexGuard,
        atomic::{AtomicBool, Ordering},
    },
};

use chrono::{DateTime, Datelike, Days, Local, Months, NaiveDate, NaiveDateTime, Weekday};
use eframe::egui::{
    Align2, CentralPanel, Color32, ColorImage, Context, FontId, Frame, Margin, Panel, Rect,
    RichText, Ui, Vec2, ViewportBuilder, ViewportCommand, ViewportId, vec2,
};
use egui_plot::{
    FilledArea, GridInput, GridMark, HLine, Line, LineStyle, Plot, PlotUi, Points, VLine,
};

use super::theme;
use crate::model::{HistoryEntry, State, Stock};

const SECONDS_PER_DAY: f64 = 86_400.0;

/// Open chart windows. They are deferred viewports, which repaint independently of the main
/// window and, unlike immediate ones, support screenshots.
pub struct ChartWindows {
    open: BTreeMap<String, Arc<ChartWindow>>,
    state: Arc<Mutex<State>>,
    /// Where "Save PNG" puts its files.
    image_dir: PathBuf,
}

struct ChartWindow {
    symbol: String,
    state: Arc<Mutex<State>>,
    image_dir: PathBuf,
    closed: AtomicBool,
}

impl ChartWindows {
    pub fn new(state: Arc<Mutex<State>>, image_dir: PathBuf) -> Self {
        Self {
            open: BTreeMap::new(),
            state,
            image_dir,
        }
    }

    /// Open a chart, or bring it to the front if it is already open.
    pub fn open(&mut self, ctx: &Context, symbol: String) {
        if self.open.contains_key(&symbol) {
            ctx.send_viewport_cmd_to(viewport_id(&symbol), ViewportCommand::Focus);
            return;
        }
        let window = ChartWindow {
            symbol: symbol.clone(),
            state: Arc::clone(&self.state),
            image_dir: self.image_dir.clone(),
            closed: AtomicBool::new(false),
        };
        self.open.insert(symbol, Arc::new(window));
        ctx.request_repaint();
    }

    /// Keep the open windows alive and up to date. Must be called without holding the state lock.
    pub fn show(&mut self, ctx: &Context) {
        {
            let state = lock(&self.state);
            self.open.retain(|symbol, window| {
                state.stock(symbol).is_some() && !window.closed.load(Ordering::Relaxed)
            });
        }
        for (symbol, window) in &self.open {
            let builder = ViewportBuilder::default()
                .with_title(format!("{symbol} — Chart"))
                .with_inner_size([1050.0, 620.0]);
            let window = Arc::clone(window);
            ctx.show_viewport_deferred(viewport_id(symbol), builder, move |ui, _| window.show(ui));
            // The main window is repainted on engine updates; pass that on.
            ctx.request_repaint_of(viewport_id(symbol));
        }
    }
}

fn viewport_id(symbol: &str) -> ViewportId {
    ViewportId::from_hash_of(("chart", symbol))
}

fn lock(state: &Mutex<State>) -> MutexGuard<'_, State> {
    state.lock().expect("engine thread panicked")
}

impl ChartWindow {
    fn show(&self, ui: &mut Ui) {
        if ui.ctx().input(|i| i.viewport().close_requested()) {
            self.closed.store(true, Ordering::Relaxed);
            ui.ctx().request_repaint_of(ViewportId::ROOT);
        }

        let mut zoom = None;
        let mut reset = false;
        Panel::bottom("chart_tools").show(ui, |ui| {
            ui.horizontal(|ui| {
                if ui.button("+").on_hover_text("Zoom in").clicked() {
                    zoom = Some(1.25);
                }
                if ui.button("−").on_hover_text("Zoom out").clicked() {
                    zoom = Some(0.8);
                }
                reset = ui.button("Reset view").clicked();
                if ui.button("Save PNG").clicked() {
                    self.save_png(ui.ctx());
                }
                let hint = "Scroll to zoom, drag to pan, right-drag to zoom into a box";
                ui.label(RichText::new(hint).small().color(theme::MUTED));
            });
        });
        CentralPanel::default().show(ui, |ui| {
            if let Some(stock) = lock(&self.state).stock(&self.symbol) {
                heading(ui, stock);
                ui.add_space(4.0);
                plot(ui, stock, zoom, reset);
            }
        });
    }

    fn save_png(&self, ctx: &Context) {
        let name = format!(
            "{}_{}.png",
            self.symbol,
            Local::now().format("%Y-%m-%d_%H%M%S")
        );
        let path = self.image_dir.join(name);
        let (state, ctx_handle) = (Arc::clone(&self.state), ctx.clone());
        ctx.request_screenshot(move |image| {
            let message = match write_png(&path, &image) {
                Ok(()) => format!("Chart saved to {}", path.display()),
                Err(err) => format!("✖ Could not save chart: {err}"),
            };
            lock(&state).log(message);
            ctx_handle.request_repaint_of(ViewportId::ROOT);
        });
    }
}

/// Symbol and price, followed by the forecast in words.
fn heading(ui: &mut Ui, stock: &Stock) {
    ui.horizontal(|ui| {
        ui.label(theme::semibold(&stock.symbol, 24.0));
        if let Some(p) = &stock.prediction {
            ui.label(RichText::new(theme::money(p.current_price)).size(24.0));
            ui.add_space(16.0);
            ui.label(theme::muted("Next day"));
            let forecast = format!(
                "{} ({})",
                theme::money(p.avg),
                theme::percent_change(p.avg / p.current_price - 1.0)
            );
            ui.label(theme::semibold(forecast, 14.0).color(theme::FORECAST));
            let range = format!(
                "between {} and {}",
                theme::money(p.worst),
                theme::money(p.best)
            );
            ui.label(theme::muted(range));
        }
        theme::right_aligned(ui, |ui| {
            // Right to left, so listed in reverse.
            for (name, color) in [
                ("Worst case", theme::DOWN),
                ("Best case", theme::UP),
                ("Forecast", theme::FORECAST),
                ("Close", theme::PETROL),
            ] {
                ui.label(theme::muted(name));
                theme::dot(ui, color);
                ui.add_space(6.0);
            }
        });
    });
}

fn write_png(path: &Path, screenshot: &ColorImage) -> Result<(), String> {
    if let Some(dir) = path.parent() {
        fs::create_dir_all(dir).map_err(|e| e.to_string())?;
    }
    let [width, height] = screenshot.resolution().map(|side| side as u32);
    image::save_buffer(
        path,
        screenshot.as_raw(),
        width,
        height,
        image::ColorType::Rgba8,
    )
    .map_err(|e| e.to_string())
}

/// Forecast points from today on: archived ones plus the current prediction, which is for the
/// next weekday.
fn forecast(stock: &Stock, now: NaiveDateTime) -> Vec<HistoryEntry> {
    let mut points: Vec<HistoryEntry> = stock
        .history
        .iter()
        .filter(|e| e.date.date() >= now.date())
        .cloned()
        .collect();
    if let Some(p) = &stock.prediction {
        let mut date = now + Days::new(1);
        while matches!(date.weekday(), Weekday::Sat | Weekday::Sun) {
            date = date + Days::new(1);
        }
        points.push(HistoryEntry {
            date,
            avg: p.avg,
            best: p.best,
            worst: p.worst,
        });
    }
    points.sort_by_key(|e| e.date);
    points
}

fn plot(ui: &mut Ui, stock: &Stock, zoom: Option<f32>, reset: bool) {
    let now = Local::now().naive_local();
    let actual: Vec<[f64; 2]> = stock
        .closes
        .iter()
        .map(|(day, close)| {
            [
                day_number(day.and_hms_opt(0, 0, 0).expect("midnight")),
                *close,
            ]
        })
        .collect();
    let forecast = forecast(stock, now);
    let scroll = ui.input(|i| i.smooth_scroll_delta().y);

    let mut plot = Plot::new(("chart", &stock.symbol))
        .y_axis_label("Price (USD)")
        .x_grid_spacer(date_marks)
        .x_axis_formatter(|mark, _| {
            to_datetime(mark.value).map_or_else(String::new, |d| d.format("%b %d '%y").to_string())
        })
        .label_formatter(|_| None)
        .show_crosshair(false)
        .grid_color(theme::LINE)
        .allow_scroll(false);
    if reset {
        plot = plot.reset();
    }
    let shown = plot.show(ui, move |plot_ui| {
        draw_series(plot_ui, &actual, &forecast, day_number(now));
        if let Some(factor) = zoom {
            let center = plot_ui.plot_bounds().center();
            plot_ui.zoom_bounds(Vec2::splat(factor), center);
        }
        if plot_ui.response().hovered() && scroll != 0.0 {
            plot_ui.zoom_bounds_around_hovered(Vec2::splat((scroll / 300.0).exp()));
        }
        draw_hover(plot_ui, &actual, &forecast)
    });
    if let Some(text) = shown.inner {
        info_box(ui, shown.response.rect, text);
    }
}

fn draw_series(plot_ui: &mut PlotUi, actual: &[[f64; 2]], forecast: &[HistoryEntry], today: f64) {
    if !actual.is_empty() {
        plot_ui.line(
            Line::new("Actual Close", actual.to_vec())
                .color(theme::PETROL)
                .width(2.0),
        );
    }
    if !forecast.is_empty() {
        // Start every forecast line at the last actual close.
        let start = actual.last().map(|&[x, close]| (x, close, close, close));
        let points: Vec<(f64, f64, f64, f64)> = start
            .into_iter()
            .chain(
                forecast
                    .iter()
                    .map(|e| (day_number(e.date), e.avg, e.best, e.worst)),
            )
            .collect();
        let xs: Vec<f64> = points.iter().map(|p| p.0).collect();
        let low: Vec<f64> = points.iter().map(|p| p.2.min(p.3)).collect();
        let high: Vec<f64> = points.iter().map(|p| p.2.max(p.3)).collect();
        let series = |pick: fn(&(f64, f64, f64, f64)) -> f64| -> Vec<[f64; 2]> {
            points.iter().map(|p| [p.0, pick(p)]).collect()
        };

        plot_ui.add(
            FilledArea::new("Predicted Range", &xs, &low, &high)
                .fill_color(theme::FORECAST_BAND.gamma_multiply(0.6)),
        );
        let dashed = LineStyle::dashed_loose();
        plot_ui.line(
            Line::new("Best Case", series(|p| p.2))
                .color(theme::UP)
                .style(dashed),
        );
        plot_ui.line(
            Line::new("Worst Case", series(|p| p.3))
                .color(theme::DOWN)
                .style(dashed),
        );
        plot_ui.line(
            Line::new("Avg Prediction", series(|p| p.1))
                .color(theme::FORECAST)
                .width(2.0),
        );
        let markers: Vec<[f64; 2]> = forecast
            .iter()
            .map(|e| [day_number(e.date), e.avg])
            .collect();
        plot_ui.points(
            Points::new("Avg Prediction", markers)
                .color(theme::FORECAST)
                .radius(4.0),
        );
    }
    plot_ui.vline(
        VLine::new("Today", today)
            .color(theme::MUTED)
            .style(LineStyle::dotted_dense()),
    );
}

/// Snap to the nearest data point under the pointer and return its description.
fn draw_hover(
    plot_ui: &mut PlotUi,
    actual: &[[f64; 2]],
    forecast: &[HistoryEntry],
) -> Option<String> {
    if !plot_ui.response().hovered() {
        return None;
    }
    let pointer = plot_ui.pointer_coordinate()?;
    let distance = |x: f64| (x - pointer.x).abs();
    let in_forecast = forecast
        .first()
        .is_some_and(|e| pointer.x >= day_number(e.date));

    let (point, color, text) = if in_forecast || actual.is_empty() {
        let nearest = forecast
            .iter()
            .min_by(|a, b| distance(day_number(a.date)).total_cmp(&distance(day_number(b.date))));
        let e = nearest?;
        let text = format!(
            "{}  [Forecast]\nAvg:   {}\nBest:  {}\nWorst: {}",
            e.date.format("%Y-%m-%d"),
            theme::money(e.avg),
            theme::money(e.best),
            theme::money(e.worst)
        );
        ([day_number(e.date), e.avg], theme::FORECAST, text)
    } else {
        let nearest = actual
            .iter()
            .min_by(|a, b| distance(a[0]).total_cmp(&distance(b[0])));
        let &[x, close] = nearest?;
        let day = to_datetime(x).map_or_else(String::new, |d| d.format("%Y-%m-%d").to_string());
        (
            [x, close],
            theme::PETROL,
            format!("{day}  [Actual]\nClose: {}", theme::money(close)),
        )
    };

    let style = LineStyle::dotted_dense();
    plot_ui.vline(
        VLine::new("", point[0])
            .color(theme::MUTED)
            .style(style)
            .allow_hover(false),
    );
    plot_ui.hline(
        HLine::new("", point[1])
            .color(theme::MUTED)
            .style(style)
            .allow_hover(false),
    );
    plot_ui.points(
        Points::new("", vec![point])
            .color(color)
            .radius(5.0)
            .allow_hover(false),
    );
    Some(text)
}

fn info_box(ui: &Ui, plot_area: Rect, text: String) {
    let painter = ui.painter();
    let ink = Color32::from_gray(0x21);
    let galley = painter.layout_no_wrap(text, FontId::proportional(13.0), ink);
    let corner = plot_area.right_bottom() - vec2(20.0, 20.0);
    let rect = Align2::RIGHT_BOTTOM.anchor_size(corner, galley.size());
    let frame = Frame::new()
        .fill(Color32::from_white_alpha(240))
        .stroke((1.0, Color32::from_gray(0xaa)))
        .corner_radius(4)
        .inner_margin(Margin::same(8));
    painter.add(frame.paint(rect));
    painter.galley(rect.min, galley, ink);
}

// ── Date axis: x is fractional days since the Unix epoch ────────────────

fn day_number(date: NaiveDateTime) -> f64 {
    date.and_utc().timestamp() as f64 / SECONDS_PER_DAY
}

fn to_datetime(day: f64) -> Option<NaiveDateTime> {
    DateTime::from_timestamp((day * SECONDS_PER_DAY).round() as i64, 0).map(|d| d.naive_utc())
}

/// Grid lines on whole days, weeks, months or quarters, depending on the visible range.
fn date_marks(input: GridInput) -> Vec<GridMark> {
    let (min, max) = input.bounds;
    let days = max - min;
    let mark = |date: NaiveDate, step_size: f64| GridMark {
        value: day_number(date.and_hms_opt(0, 0, 0).expect("midnight")),
        step_size,
    };
    // Far outside any real price history; avoids generating endless marks.
    if !(0.0..=36_500.0).contains(&days) {
        return Vec::new();
    }
    let Some(start) = to_datetime(min.floor()).map(|d| d.date()) else {
        return Vec::new();
    };

    let month_step = match days {
        ..=60.0 => {
            let step = match days {
                ..=10.0 => 1,
                ..=20.0 => 2,
                _ => 7,
            };
            let first = (min / f64::from(step)).ceil() as i64;
            let last = (max / f64::from(step)).floor() as i64;
            return (first..=last)
                .map(|i| GridMark {
                    value: (i * i64::from(step)) as f64,
                    step_size: f64::from(step),
                })
                .collect();
        }
        ..=400.0 => 1,
        ..=1200.0 => 3,
        _ => 12,
    };
    let first_of_year = start.with_day(1).and_then(|d| d.with_month(1));
    std::iter::successors(first_of_year, |d| {
        d.checked_add_months(Months::new(month_step))
    })
    .map(|date| mark(date, f64::from(month_step) * 30.0))
    .skip_while(|m| m.value < min)
    .take_while(|m| m.value <= max)
    .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{Learning, Prediction, Settings};

    fn number(date: &str) -> f64 {
        day_number(
            date.parse::<NaiveDate>()
                .unwrap()
                .and_hms_opt(0, 0, 0)
                .unwrap(),
        )
    }

    fn marks(from: &str, to: &str) -> Vec<String> {
        date_marks(GridInput {
            bounds: (number(from), number(to)),
            base_step_size: 1.0,
        })
        .iter()
        .map(|m| to_datetime(m.value).unwrap().format("%Y-%m-%d").to_string())
        .collect()
    }

    #[test]
    fn long_ranges_are_marked_on_month_starts() {
        assert_eq!(
            marks("2025-11-15", "2026-02-20"),
            ["2025-12-01", "2026-01-01", "2026-02-01"]
        );
        assert_eq!(
            marks("2026-05-04", "2026-05-06"),
            ["2026-05-04", "2026-05-05", "2026-05-06"]
        );
    }

    #[test]
    fn current_prediction_is_drawn_on_the_next_weekday() {
        let mut stock = Stock::new("SPY".into(), Settings::default());
        stock.prediction = Some(Prediction {
            current_price: 1.0,
            confidence: 0.5,
            sentiment: "Neutral".into(),
            recommendation: "HOLD".into(),
            best: 3.0,
            avg: 2.0,
            worst: 1.0,
            network: 2.0,
            strategy_score: None,
            error: 0.01,
            no_change: 0.01,
            learning: Learning::LevelledOff,
        });
        let friday = NaiveDate::from_ymd_opt(2026, 5, 1)
            .unwrap()
            .and_hms_opt(12, 0, 0)
            .unwrap();
        let points = forecast(&stock, friday);
        assert_eq!(points.len(), 1);
        assert_eq!(
            points[0].date.date(),
            NaiveDate::from_ymd_opt(2026, 5, 4).unwrap()
        );
    }
}
