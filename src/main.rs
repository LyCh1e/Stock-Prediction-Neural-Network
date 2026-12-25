//! Stock Price Predictor: Rust UI and process orchestration on top of the Python data/ML worker.

mod engine;
mod market;
mod model;
mod scoring;
mod strategies;
mod symbols;
mod ui;
mod worker;

use std::{env, path::PathBuf};

use eframe::egui::ViewportBuilder;

fn main() -> eframe::Result {
    let Some(project_dir) = find_project_dir() else {
        eprintln!(
            "{} not found. Run the app from the project directory.",
            worker::SCRIPT
        );
        std::process::exit(1);
    };

    let options = eframe::NativeOptions {
        viewport: ViewportBuilder::default()
            .with_inner_size([1200.0, 780.0])
            .with_min_inner_size([1080.0, 520.0]),
        ..Default::default()
    };
    eframe::run_native(
        "Stock Price Predictor — Yahoo Finance",
        options,
        Box::new(|cc| {
            ui::theme::apply(&cc.egui_ctx);
            let ctx = cc.egui_ctx.clone();
            let engine = engine::start(project_dir.clone(), move || ctx.request_repaint());
            Ok(Box::new(ui::App::new(engine, project_dir)))
        }),
    )
}

/// The directory holding the worker script and data files: the current one or a parent of the
/// executable (which covers `target/release/`).
fn find_project_dir() -> Option<PathBuf> {
    let current = env::current_dir().ok();
    let executable = env::current_exe().ok();
    current
        .into_iter()
        .chain(
            executable
                .iter()
                .flat_map(|exe| exe.ancestors())
                .map(PathBuf::from),
        )
        .find(|dir| dir.join(worker::SCRIPT).is_file())
}
