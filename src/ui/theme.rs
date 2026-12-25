//! Visual language shared by all views: palette, type, tables and the forecast range strip.

use std::sync::Arc;

use eframe::egui::{
    self, Align, Button, Color32, Context, CornerRadius, CursorIcon, DragValue, FontData,
    FontDefinitions, FontFamily, FontId, Layout, Margin, Rect, Response, RichText, Sense, Stroke,
    Style, TextStyle, Ui, Vec2, WidgetText, pos2, vec2,
};
use egui_extras::{Column, TableBuilder, TableRow};

use crate::model::{Learning, MAX_TARGET, Prediction};

pub const PETROL: Color32 = Color32::from_rgb(0x0b, 0x4f, 0x5c);
pub const INK: Color32 = Color32::from_rgb(0x16, 0x23, 0x2b);
pub const MUTED: Color32 = Color32::from_rgb(0x5a, 0x6a, 0x70);
pub const GROUND: Color32 = Color32::from_rgb(0xf3, 0xf6, 0xf6);
pub const LINE: Color32 = Color32::from_rgb(0xd8, 0xe0, 0xe0);
/// Everything predicted, as opposed to observed.
pub const FORECAST: Color32 = Color32::from_rgb(0xc2, 0x7a, 0x1a);
pub const FORECAST_BAND: Color32 = Color32::from_rgb(0xf3, 0xdf, 0xbf);
pub const UP: Color32 = Color32::from_rgb(0x1c, 0x78, 0x4a);
pub const DOWN: Color32 = Color32::from_rgb(0xb3, 0x36, 0x2d);
/// Text on the petrol header.
pub const ON_PETROL: Color32 = Color32::from_rgb(0xc4, 0xdc, 0xe0);
const SELECTED: Color32 = Color32::from_rgb(0xd9, 0xe9, 0xec);

const HEADER_HEIGHT: f32 = 30.0;
const SEMIBOLD: &str = "semibold";

pub fn apply(ctx: &Context) {
    ctx.set_fonts(fonts());
    ctx.set_theme(egui::Theme::Light);
    ctx.style_mut_of(egui::Theme::Light, style);
}

/// IBM Plex Sans: its digits share one width, so columns of prices line up.
fn fonts() -> FontDefinitions {
    let mut fonts = FontDefinitions::default();
    let regular =
        FontData::from_static(include_bytes!("../../assets/fonts/IBMPlexSans-Regular.ttf"));
    let semibold = FontData::from_static(include_bytes!(
        "../../assets/fonts/IBMPlexSans-SemiBold.ttf"
    ));
    fonts.font_data.insert("plex".into(), Arc::new(regular));
    fonts.font_data.insert(SEMIBOLD.into(), Arc::new(semibold));

    // The default fonts stay behind Plex as fallback for symbols.
    let fallback = fonts.families[&FontFamily::Proportional].clone();
    let with_fallback = |name: &str| -> Vec<String> {
        std::iter::once(name.to_owned())
            .chain(fallback.iter().cloned())
            .collect()
    };
    let bold_family = FontFamily::Name(SEMIBOLD.into());
    fonts
        .families
        .insert(FontFamily::Proportional, with_fallback("plex"));
    fonts.families.insert(bold_family, with_fallback(SEMIBOLD));
    fonts
}

fn style(style: &mut Style) {
    let regular = |size| FontId::new(size, FontFamily::Proportional);
    style.text_styles = [
        (TextStyle::Small, regular(12.0)),
        (TextStyle::Body, regular(14.0)),
        (TextStyle::Button, regular(14.0)),
        (TextStyle::Monospace, regular(13.0)),
        (
            TextStyle::Heading,
            FontId::new(18.0, FontFamily::Name(SEMIBOLD.into())),
        ),
    ]
    .into();
    style.spacing.item_spacing = vec2(8.0, 8.0);
    style.spacing.button_padding = vec2(12.0, 6.0);
    style.spacing.interact_size.y = 30.0;

    let v = &mut style.visuals;
    v.override_text_color = Some(INK);
    v.panel_fill = Color32::WHITE;
    v.window_fill = Color32::WHITE;
    v.window_stroke = Stroke::new(1.0, LINE);
    v.text_edit_bg_color = Some(Color32::WHITE);
    v.selection.bg_fill = SELECTED;
    v.selection.stroke = Stroke::new(1.5, PETROL);
    v.widgets.noninteractive.bg_stroke = Stroke::new(1.0, LINE);
    let states = [
        (
            &mut v.widgets.inactive,
            Color32::WHITE,
            Color32::from_rgb(0xb9, 0xc6, 0xc8),
        ),
        (&mut v.widgets.hovered, GROUND, PETROL),
        (&mut v.widgets.active, SELECTED, PETROL),
        (&mut v.widgets.open, GROUND, PETROL),
    ];
    for (widget, fill, border) in states {
        widget.weak_bg_fill = fill;
        widget.bg_fill = fill;
        widget.bg_stroke = Stroke::new(1.0, border);
        widget.corner_radius = CornerRadius::same(4);
        widget.expansion = 0.0;
    }
}

pub fn semibold(text: impl Into<String>, size: f32) -> RichText {
    RichText::new(text).font(FontId::new(size, FontFamily::Name(SEMIBOLD.into())))
}

pub fn muted(text: impl Into<String>) -> RichText {
    RichText::new(text).color(MUTED)
}

/// The one button per view that carries its main action.
pub fn primary_button(text: &str) -> Button<'static> {
    Button::new(semibold(text, 14.0).color(Color32::WHITE))
        .fill(PETROL)
        .stroke(Stroke::new(1.0, PETROL))
}

pub fn filter_box(ui: &mut Ui, filter: &mut String) {
    ui.add(
        egui::TextEdit::singleline(filter)
            .hint_text("Filter symbols")
            .desired_width(130.0)
            .margin(Margin::symmetric(8, 6)),
    );
}

/// Whether `symbol` contains the filter text, ignoring case.
pub fn matches_filter(symbol: &str, filter: &str) -> bool {
    symbol.contains(&filter.trim().to_uppercase())
}

/// A table column: words read from the left, numbers align on the right.
pub struct Col {
    title: &'static str,
    /// `None` takes the remaining width.
    width: Option<f32>,
    align: Align,
}

impl Col {
    pub const fn text(title: &'static str, width: f32) -> Self {
        Self {
            title,
            width: Some(width),
            align: Align::Min,
        }
    }

    pub const fn number(title: &'static str, width: f32) -> Self {
        Self {
            title,
            width: Some(width),
            align: Align::Max,
        }
    }

    pub const fn rest(title: &'static str) -> Self {
        Self {
            title,
            width: None,
            align: Align::Min,
        }
    }

    fn layout(&self) -> Layout {
        match self.align {
            Align::Max => Layout::right_to_left(Align::Center),
            _ => Layout::left_to_right(Align::Center),
        }
    }
}

/// Table filling the available space, with a rule between rows.
pub fn table(
    ui: &mut Ui,
    columns: &[Col],
    row_height: f32,
    rows: usize,
    mut add_row: impl FnMut(&mut Row),
) {
    ui.scope(|ui| {
        ui.spacing_mut().item_spacing = Vec2::ZERO;
        let mut builder = TableBuilder::new(ui)
            .sense(Sense::click())
            .cell_margin(Margin::symmetric(10, 0))
            .auto_shrink(false);
        for column in columns {
            builder = builder.column(match column.width {
                Some(width) => Column::exact(width),
                None => Column::remainder().at_least(80.0).clip(true),
            });
        }
        builder
            .header(HEADER_HEIGHT, |mut header| {
                for column in columns {
                    header.col(|ui| {
                        ui.with_layout(column.layout(), |ui| {
                            ui.add(egui::Label::new(muted(column.title).small()).selectable(false));
                        });
                    });
                }
            })
            .body(|body| {
                body.rows(row_height, rows, |mut row| {
                    row.set_overline(true);
                    add_row(&mut Row { row, columns });
                });
            });
    });
}

pub struct Row<'a, 'b, 'c> {
    row: TableRow<'a, 'b>,
    columns: &'c [Col],
}

impl Row<'_, '_, '_> {
    pub fn index(&self) -> usize {
        self.row.index()
    }

    /// Must be called before the first cell.
    pub fn select(&mut self, selected: bool) {
        self.row.set_selected(selected);
    }

    pub fn cell(&mut self, text: impl Into<WidgetText>) {
        self.widget(|ui| {
            ui.add(egui::Label::new(text).selectable(false).truncate());
        });
    }

    pub fn widget(&mut self, add_contents: impl FnOnce(&mut Ui)) {
        let layout = self.columns[self.row.col_index()].layout();
        self.row.col(|ui| {
            ui.with_layout(layout, add_contents);
        });
    }

    pub fn response(&self) -> Response {
        self.row.response()
    }
}

/// The forecast at a glance: a band from worst to best with a dot at the average, drawn relative
/// to a centre line. All values are fractions of the centre; `scale` is the half-width.
pub struct RangeStrip {
    pub worst: f64,
    pub best: f64,
    pub avg: f64,
    /// Where the price actually ended up, once known.
    pub actual: Option<f64>,
    pub scale: f64,
}

impl RangeStrip {
    pub fn show(&self, ui: &mut Ui) -> Response {
        let (rect, response) =
            ui.allocate_exact_size(vec2(ui.available_width(), 18.0), Sense::hover());
        let painter = ui.painter().with_clip_rect(rect.expand(2.0));
        let x = |value: f64| {
            let t = (value / self.scale).clamp(-1.0, 1.0) as f32;
            rect.center().x + t * (rect.width() / 2.0 - 4.0)
        };
        let y = rect.center().y;

        painter.hline(rect.x_range(), y, Stroke::new(1.0, LINE));
        let (low, high) = (x(self.worst.min(self.best)), x(self.worst.max(self.best)));
        let band = Rect::from_min_max(pos2(low, y - 5.0), pos2(high.max(low + 2.0), y + 5.0));
        painter.rect_filled(band, 2.0, FORECAST_BAND);
        painter.vline(rect.center().x, rect.y_range(), Stroke::new(1.0, MUTED));
        painter.circle_filled(pos2(x(self.avg), y), 4.0, FORECAST);
        if let Some(actual) = self.actual {
            let mark = Rect::from_center_size(pos2(x(actual), y), vec2(3.0, 16.0));
            painter.rect_filled(mark, 1.0, INK);
        }
        response
    }
}

/// Recent closes as a small line.
pub fn sparkline(ui: &mut Ui, values: &[f64]) {
    let (rect, _) = ui.allocate_exact_size(vec2(ui.available_width(), 24.0), Sense::hover());
    let min = values.iter().copied().fold(f64::INFINITY, f64::min);
    let max = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if values.len() < 2 || max <= min {
        return;
    }
    let points = values
        .iter()
        .enumerate()
        .map(|(i, v)| {
            let x = i as f32 / (values.len() - 1) as f32;
            let y = ((v - min) / (max - min)) as f32;
            pos2(
                egui::lerp(rect.x_range(), x),
                egui::lerp(rect.bottom()..=rect.top(), y),
            )
        })
        .collect();
    ui.painter().line(points, Stroke::new(1.5, PETROL));
}

/// Coloured status dot. Painted, so it does not depend on font glyphs.
pub fn dot(ui: &mut Ui, color: Color32) {
    let (rect, _) = ui.allocate_exact_size(vec2(10.0, 10.0), Sense::hover());
    ui.painter().circle_filled(rect.center(), 4.0, color);
}

/// Lay out `add_contents` from the right edge of the current row.
pub fn right_aligned<R>(ui: &mut Ui, add_contents: impl FnOnce(&mut Ui) -> R) -> R {
    ui.with_layout(Layout::right_to_left(Align::Center), add_contents)
        .inner
}

pub const TARGET_MEANING: &str = "How close to the real price the forecast should get. \
     The model trains until its error is this small or stops shrinking, \
     and the range reaches this far above and below the forecast.";

/// Show a number field that is changed by typing only, not by dragging.
pub fn typed(ui: &mut Ui, value: DragValue) -> Response {
    ui.add(value.speed(0.0)).on_hover_cursor(CursorIcon::Text)
}

/// Number field for a target error in percent. The unit belongs next to it.
pub fn target_field(target: &mut f64) -> DragValue<'_> {
    DragValue::new(target)
        .range(0.0..=MAX_TARGET)
        .speed(0.01)
        .fixed_decimals(2)
}

/// How the error of a model compares with its target, in words.
pub fn explain_error(p: &Prediction, target: f64) -> String {
    let outcome = match p.learning {
        Learning::Improving => "It is still improving and trains on with the next update.",
        Learning::Reached => "The target is reached.",
        Learning::LevelledOff => "More training no longer helps. It tries again with new prices.",
    };
    format!(
        "On recent days it had not learned from, the network was off by {:.2}% on average. \
         The target is {target:.2}%.\n{outcome}\n\n\
         Assuming the price stays the same was off by {:.2}%.",
        p.error * 100.0,
        p.no_change * 100.0
    )
}

pub fn money(value: f64) -> String {
    format!("${value:.2}")
}

/// Signed percentage for a fraction, e.g. `+1.25%`.
pub fn percent_change(fraction: f64) -> String {
    format!("{:+.2}%", fraction * 100.0)
}
