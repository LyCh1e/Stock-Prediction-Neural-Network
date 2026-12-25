//! Stock Price Predictor: Rust UI and process orchestration on top of the Python data/ML worker.
#![cfg_attr(all(windows, not(debug_assertions)), windows_subsystem = "windows")]

mod bundle;
mod console;
mod engine;
mod market;
mod model;
mod scoring;
mod strategies;
mod symbols;
mod ui;
mod worker;

use std::{env, fs, path::PathBuf};

use eframe::egui::ViewportBuilder;

fn main() -> eframe::Result {
    let Some(project_dir) = find_project_dir().or_else(own_data_dir) else {
        console::show_error(&format!(
            "{} was not found. Keep the program in the project folder, next to the other files.",
            worker::SCRIPT
        ));
        std::process::exit(1);
    };
    console::start_log(&project_dir);

    let options = eframe::NativeOptions {
        viewport: ViewportBuilder::default()
            .with_inner_size([1200.0, 780.0])
            .with_min_inner_size([1080.0, 520.0]),
        ..Default::default()
    };
    let result = eframe::run_native(
        "Stock Price Predictor — Yahoo Finance",
        options,
        Box::new(|cc| {
            ui::theme::apply(&cc.egui_ctx);
            let ctx = cc.egui_ctx.clone();
            let engine = engine::start(project_dir.clone(), move || ctx.request_repaint());
            Ok(Box::new(ui::App::new(engine, project_dir)))
        }),
    );
    if let Err(err) = &result {
        console::show_error(&format!("The window could not be opened: {err}"));
    }
    result
}

/// Where the program keeps its data when it is used on its own, with the Python part inside.
fn own_data_dir() -> Option<PathBuf> {
    let dir = env::home_dir()?.join("Stock Price Predictor");
    (bundle::exists() && fs::create_dir_all(&dir).is_ok()).then_some(dir)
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
