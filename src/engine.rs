//! Background engine: owns the Python worker, the per-symbol job queues and the
//! auto-update schedule. Runs on its own thread, so jobs keep going when the window is hidden.
//!
//! The UI sends [`Command`]s and renders the shared [`State`]; it never talks to the worker.

use std::{
    collections::{HashMap, VecDeque},
    io,
    path::PathBuf,
    sync::{
        Arc, Mutex, MutexGuard,
        mpsc::{self, Receiver, RecvTimeoutError, Sender},
    },
    thread,
    time::{Duration, Instant},
};

use chrono::{Local, Timelike};
use serde::{Deserialize, de::DeserializeOwned};
use serde_json::{Map, Value, json};

use crate::{
    model::{
        CheckItem, CheckState, Close, Dialog, HistoryEntry, LastPull, Phase, Prediction, Settings,
        State, Stock, StockStatus,
    },
    scoring::{self, ScoreReport},
    strategies::{self, Book, Catalog, Mix},
    symbols,
    worker::{Worker, WorkerMessage},
};

/// Round-robin adaptive updates, one symbol per tick (~1000 per hour).
const UPDATE_INTERVAL: Duration = Duration::from_millis(3600);
const PREDICT_INTERVAL: Duration = Duration::from_secs(5 * 60);
const DATA_INTERVAL: Duration = Duration::from_secs(15 * 60);
const EXPORT_INTERVAL: Duration = Duration::from_secs(20 * 60);
const FIRST_DATA_PULL: Duration = Duration::from_secs(2);

#[derive(Debug)]
pub enum Command {
    Add {
        symbol: String,
        settings: Settings,
    },
    Remove(Vec<String>),
    UpdateSettings {
        symbol: String,
        settings: Settings,
    },
    /// Use one target, in percent, for every stock.
    SetTarget(f64),
    /// Change the mix of one stock, or the shared one without a symbol. `mix: None` makes the
    /// stock follow the shared mix again.
    SetStrategies {
        symbol: Option<String>,
        mix: Option<Mix>,
    },
    /// Show what a mix says about a stock, without applying it.
    EvaluateStrategies {
        symbol: String,
        mix: Mix,
    },
    PredictAll,
    UpdateAll,
    RefreshData,
    ExportPredictions,
    ExportScores,
    ViewScore(String),
    /// Start over with a fresh worker, after a failed startup or a worker crash.
    Restart,
}

enum Input {
    Command(Command),
    Worker { run: u64, message: WorkerMessage },
}

/// The UI's connection to the engine.
pub struct Handle {
    state: Arc<Mutex<State>>,
    inputs: Sender<Input>,
}

impl Handle {
    pub fn shared(&self) -> Arc<Mutex<State>> {
        Arc::clone(&self.state)
    }

    pub fn send(&self, command: Command) {
        // Fails only if the engine thread is gone, which poisons or freezes the state anyway.
        let _ = self.inputs.send(Input::Command(command));
    }
}

/// Start the engine thread. `on_change` is called whenever the state may have changed.
pub fn start(project_dir: PathBuf, on_change: impl Fn() + Send + 'static) -> Handle {
    let state = Arc::new(Mutex::new(State::new()));
    let (tx, rx) = mpsc::channel();
    let mut engine = Engine {
        state: Arc::clone(&state),
        symbols_file: project_dir.join(symbols::FILE_NAME),
        strategies_file: project_dir.join(strategies::FILE_NAME),
        project_dir,
        inputs: tx.clone(),
        run: 0,
        worker: None,
        pending: HashMap::new(),
        queues: HashMap::new(),
        next_tracking_id: 0,
        evaluation_id: 0,
        schedule: None,
    };
    thread::spawn(move || engine.run(&rx, on_change));
    Handle { state, inputs: tx }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Job {
    Train,
    Predict,
    Update,
    RefreshData,
}

/// Jobs of one tracked symbol; at most one runs at a time.
struct SymbolQueue {
    /// Distinguishes this tracking period from an earlier one of a removed and re-added symbol.
    tracking_id: u64,
    active: Option<Job>,
    waiting: VecDeque<Job>,
}

/// What to do with the score inputs once the worker has gathered them.
#[derive(Clone, Copy)]
enum ScorePurpose {
    View,
    AutoExport,
    ManualExport { migrated: u64 },
}

/// What an in-flight request was for.
enum Pending {
    CheckPackages,
    EnsureFiles,
    /// Holds the file checks, which are complete once the saved mixes have been read.
    StrategyCatalog(Vec<CheckItem>),
    Evaluation(u64),
    Job {
        symbol: String,
        tracking_id: u64,
        job: Job,
    },
    SaveHistory {
        symbol: String,
    },
    MigrateScores,
    ScoreInputs(ScorePurpose),
    WriteScores(ScorePurpose),
    WritePredictions {
        manual: bool,
    },
}

struct Schedule {
    update: Instant,
    predict: Instant,
    data: Instant,
    export: Instant,
    next_symbol: usize,
}

impl Schedule {
    fn new(now: Instant) -> Self {
        Self {
            update: now + UPDATE_INTERVAL,
            predict: now + PREDICT_INTERVAL,
            data: now + FIRST_DATA_PULL,
            export: now + EXPORT_INTERVAL,
            next_symbol: 0,
        }
    }

    fn next_due(&self) -> Instant {
        self.update
            .min(self.predict)
            .min(self.data)
            .min(self.export)
    }
}

/// Advance `due` if it has passed; returns whether it had.
fn take_due(due: &mut Instant, interval: Duration, now: Instant) -> bool {
    let is_due = *due <= now;
    if is_due {
        *due = now + interval;
    }
    is_due
}

#[derive(Deserialize)]
struct JobResult {
    prediction: Option<Prediction>,
    closes: Vec<Close>,
    history: Option<Vec<HistoryEntry>>,
}

#[derive(Deserialize)]
struct ScoreInputs {
    excel_history: Vec<HistoryEntry>,
    csv_history: Vec<HistoryEntry>,
    closes: Vec<Close>,
}

struct Engine {
    state: Arc<Mutex<State>>,
    project_dir: PathBuf,
    symbols_file: PathBuf,
    strategies_file: PathBuf,
    inputs: Sender<Input>,
    /// Incremented per worker process, so messages of a replaced worker are ignored.
    run: u64,
    worker: Option<Worker>,
    pending: HashMap<u64, Pending>,
    queues: HashMap<String, SymbolQueue>,
    next_tracking_id: u64,
    /// Identifies the latest strategy evaluation, so that overtaken ones are dropped.
    evaluation_id: u64,
    /// Set once startup has completed.
    schedule: Option<Schedule>,
}

impl Engine {
    fn run(&mut self, inputs: &Receiver<Input>, on_change: impl Fn()) {
        self.start_worker();
        on_change();
        loop {
            let input = match &self.schedule {
                Some(schedule) => {
                    let wait = schedule
                        .next_due()
                        .saturating_duration_since(Instant::now());
                    inputs.recv_timeout(wait)
                }
                None => inputs.recv().map_err(|_| RecvTimeoutError::Disconnected),
            };
            match input {
                Ok(Input::Command(command)) => self.handle_command(command),
                Ok(Input::Worker { run, message }) if run == self.run => {
                    self.handle_worker(message);
                }
                Ok(Input::Worker { .. }) | Err(RecvTimeoutError::Timeout) => {}
                Err(RecvTimeoutError::Disconnected) => return,
            }
            self.run_schedule();
            on_change();
        }
    }

    fn state(&self) -> MutexGuard<'_, State> {
        self.state.lock().expect("UI thread panicked")
    }

    fn log(&self, message: impl AsRef<str>) {
        self.state().log(message);
    }

    // ── Startup ─────────────────────────────────────────────────────────

    fn start_worker(&mut self) {
        self.run += 1;
        self.pending.clear();
        self.queues.clear();
        self.schedule = None;
        {
            let mut state = self.state();
            state.phase = Phase::startup();
            state.stocks.clear();
            state.score = None;
        }

        let (run, inputs) = (self.run, self.inputs.clone());
        let set_unpacking = |value| {
            if let Phase::Startup { unpacking, .. } = &mut self.state().phase {
                *unpacking = value;
            }
        };
        let spawned = Worker::spawn(
            &self.project_dir,
            || set_unpacking(true),
            move |message| {
                let _ = inputs.send(Input::Worker { run, message });
            },
        );
        set_unpacking(false);
        match spawned {
            Ok(worker) => {
                self.worker = Some(worker);
                self.request("check_packages", &Value::Null, Pending::CheckPackages);
            }
            Err(err) => self.fail_startup(err),
        }
    }

    fn fail_startup(&mut self, message: String) {
        self.worker = None;
        if let Phase::Startup { error, .. } = &mut self.state().phase {
            *error = Some(message);
        }
    }

    fn packages_checked(&mut self, result: Result<Vec<CheckItem>, String>) {
        let items = match result {
            Ok(items) => items,
            Err(err) => return self.fail_startup(err),
        };
        let missing: Vec<_> = items
            .iter()
            .filter(|i| i.state == CheckState::Error)
            .map(|i| i.name.clone())
            .collect();
        if let Phase::Startup { packages, .. } = &mut self.state().phase {
            *packages = items;
        }
        if missing.is_empty() {
            self.request("ensure_files", &Value::Null, Pending::EnsureFiles);
        } else {
            self.fail_startup(format!(
                "Missing Python packages: {}. Run: pip install -r requirements.txt",
                missing.join(", ")
            ));
        }
    }

    fn files_checked(&mut self, result: Result<Vec<CheckItem>, String>) {
        match result {
            Ok(items) => self.request(
                "strategy_catalog",
                &Value::Null,
                Pending::StrategyCatalog(items),
            ),
            Err(err) => self.fail_startup(err),
        }
    }

    fn catalog_received(&mut self, mut items: Vec<CheckItem>, result: Result<Catalog, String>) {
        let catalog = match result {
            Ok(catalog) => catalog,
            Err(err) => return self.fail_startup(err),
        };
        let strategies_exist = self.strategies_file.exists();
        let book = Book::load(&self.strategies_file, &catalog);
        let (symbols_state, saved) = match symbols::load(&self.symbols_file) {
            Ok(saved) => (CheckState::Ok, Ok(saved)),
            Err(err) if err.kind() == io::ErrorKind::NotFound => (CheckState::New, Ok(Vec::new())),
            Err(err) => (CheckState::Error, Err(err)),
        };
        items.push(CheckItem {
            name: symbols::FILE_NAME.into(),
            state: symbols_state,
        });
        items.push(CheckItem {
            name: strategies::FILE_NAME.into(),
            state: match &book {
                Ok(_) if strategies_exist => CheckState::Ok,
                Ok(_) => CheckState::New,
                Err(_) => CheckState::Error,
            },
        });
        if let Some(bad) = items.iter().find(|i| i.state == CheckState::Error) {
            let message = match (&saved, &book) {
                (Err(err), _) => format!("Could not read {}: {err}", symbols::FILE_NAME),
                (_, Err(err)) => format!("Could not read {}: {err}", strategies::FILE_NAME),
                _ => format!(
                    "Could not create {}. If it is open in another program, close it there first.",
                    bad.name
                ),
            };
            if let Phase::Startup { files, .. } = &mut self.state().phase {
                *files = items;
            }
            return self.fail_startup(message);
        }

        {
            let mut state = self.state();
            state.catalog = catalog;
            state.strategies = book.unwrap_or_default();
            state.phase = Phase::Running;
        }
        self.schedule = Some(Schedule::new(Instant::now()));

        let saved = saved.unwrap_or_default();
        if !saved.is_empty() {
            self.log(format!("Loading {} saved symbol(s)…", saved.len()));
        }
        for (symbol, settings) in saved {
            self.log(format!("Queued training for {symbol} (restored from save)"));
            self.track(symbol, settings);
        }
        self.request_scores(self.symbols(), ScorePurpose::AutoExport);
    }

    // ── Commands ────────────────────────────────────────────────────────

    fn handle_command(&mut self, command: Command) {
        match command {
            Command::Add { symbol, settings } => {
                if self.queues.contains_key(&symbol) {
                    let text = format!("{symbol} is in your list already.");
                    self.state()
                        .dialogs
                        .push_back(Dialog::new("Already tracked", text));
                    return;
                }
                self.log(format!("Queued training for {symbol}"));
                self.track(symbol, settings);
                self.save_symbols();
            }
            Command::Remove(symbols) => {
                self.queues.retain(|symbol, _| !symbols.contains(symbol));
                {
                    let mut state = self.state();
                    state.stocks.retain(|s| !symbols.contains(&s.symbol));
                    for symbol in &symbols {
                        state.log(format!("Removed {symbol}"));
                    }
                }
                self.save_symbols();
            }
            Command::UpdateSettings { symbol, settings } => {
                if let Some(stock) = self.state().stock_mut(&symbol) {
                    stock.settings = settings;
                }
                self.save_symbols();
                self.enqueue(&symbol, Job::Train);
            }
            Command::SetTarget(target) => {
                for stock in &mut self.state().stocks {
                    stock.settings.target = target;
                }
                self.save_symbols();
                self.enqueue_all(Job::Update);
            }
            Command::SetStrategies { symbol, mix } => self.set_strategies(symbol, mix),
            Command::EvaluateStrategies { symbol, mix } => {
                self.evaluation_id += 1;
                self.state().evaluation = None;
                self.request(
                    "evaluate_strategies",
                    &json!({"symbol": symbol, "strategies": mix}),
                    Pending::Evaluation(self.evaluation_id),
                );
            }
            Command::PredictAll => self.enqueue_all(Job::Predict),
            Command::UpdateAll => self.enqueue_all(Job::Update),
            Command::RefreshData => {
                let count = self.queues.len();
                self.log(format!("Fetching fresh data for {count} symbol(s)…"));
                self.enqueue_all(Job::RefreshData);
            }
            Command::ExportPredictions => self.export_predictions(true),
            Command::ExportScores => {
                self.request("migrate_scores", &Value::Null, Pending::MigrateScores);
            }
            Command::ViewScore(symbol) => self.request_scores(vec![symbol], ScorePurpose::View),
            Command::Restart => self.start_worker(),
        }
    }

    /// Save a changed mix and forecast the stocks it concerns again.
    fn set_strategies(&mut self, symbol: Option<String>, mix: Option<Mix>) {
        let affected: Vec<String> = {
            let mut state = self.state();
            let state = &mut *state;
            let book = &mut state.strategies;
            match (&symbol, mix) {
                (Some(symbol), Some(mix)) => {
                    book.own.insert(symbol.clone(), mix);
                }
                (Some(symbol), None) => {
                    book.own.remove(symbol);
                }
                (None, Some(mix)) => book.shared = mix,
                (None, None) => return,
            }
            let message = match book.save(&self.strategies_file) {
                Ok(()) => format!(
                    "Strategies saved for {}.",
                    symbol.as_deref().unwrap_or("all stocks")
                ),
                Err(err) => format!("Warning: could not save strategies: {err}"),
            };
            let affected = state
                .stocks
                .iter()
                .filter(|s| s.prediction.is_some())
                .map(|s| s.symbol.clone())
                .filter(|s| match &symbol {
                    Some(symbol) => s == symbol,
                    None => !book.own.contains_key(s),
                })
                .collect();
            state.log(message);
            affected
        };
        for symbol in affected {
            self.enqueue(&symbol, Job::Predict);
        }
    }

    fn symbols(&self) -> Vec<String> {
        self.state()
            .stocks
            .iter()
            .map(|s| s.symbol.clone())
            .collect()
    }

    fn save_symbols(&self) {
        let mut state = self.state();
        let message = match symbols::save(&self.symbols_file, &state.stocks) {
            Ok(()) => "Symbols saved.".to_owned(),
            Err(err) => format!("Warning: could not save symbols: {err}"),
        };
        state.log(message);
    }

    fn track(&mut self, symbol: String, settings: Settings) {
        self.next_tracking_id += 1;
        let queue = SymbolQueue {
            tracking_id: self.next_tracking_id,
            active: None,
            waiting: VecDeque::new(),
        };
        self.queues.insert(symbol.clone(), queue);
        self.state()
            .stocks
            .push(Stock::new(symbol.clone(), settings));
        self.enqueue(&symbol, Job::Train);
    }

    // ── Jobs ────────────────────────────────────────────────────────────

    fn enqueue_all(&mut self, job: Job) {
        for symbol in self.symbols() {
            self.enqueue(&symbol, job);
        }
    }

    /// Queue a job, unless the same one is already waiting.
    fn enqueue(&mut self, symbol: &str, job: Job) {
        let Some(queue) = self.queues.get_mut(symbol) else {
            return;
        };
        if !queue.waiting.contains(&job) {
            queue.waiting.push_back(job);
        }
        self.start_next_job(symbol);
    }

    fn start_next_job(&mut self, symbol: &str) {
        loop {
            let Some(queue) = self.queues.get_mut(symbol) else {
                return;
            };
            if queue.active.is_some() {
                return;
            }
            let Some(job) = queue.waiting.pop_front() else {
                return;
            };
            let tracking_id = queue.tracking_id;

            let mut guard = self.state.lock().expect("UI thread panicked");
            let state = &mut *guard;
            let Some(stock) = state.stocks.iter_mut().find(|s| s.symbol == symbol) else {
                return;
            };
            // A symbol whose training failed has no network to work with.
            if job != Job::Train && stock.prediction.is_none() {
                state.log(format!("{symbol} not yet trained."));
                continue;
            }
            let settings = stock.settings;
            let mix = &state.strategies.mix_for(symbol).clone();
            let params = json!({
                "symbol": symbol,
                "lookback": settings.lookback,
                "epochs": settings.epochs,
                "target": settings.target,
                "layers": settings.layers,
                "nodes": settings.nodes,
                "strategies": mix,
            });
            let method = match job {
                Job::Train => {
                    stock.status = StockStatus::Training;
                    "train"
                }
                Job::Predict => {
                    state.status = format!("Predicting {symbol}…");
                    "predict"
                }
                Job::Update => {
                    state.status = format!("Updating {symbol}…");
                    "update"
                }
                Job::RefreshData => "refresh_data",
            };
            drop(guard);

            queue.active = Some(job);
            let pending = Pending::Job {
                symbol: symbol.to_owned(),
                tracking_id,
                job,
            };
            self.request(method, &params, pending);
            return;
        }
    }

    fn job_finished(
        &mut self,
        symbol: &str,
        tracking_id: u64,
        job: Job,
        result: Result<JobResult, String>,
    ) {
        match self.queues.get_mut(symbol) {
            Some(queue) if queue.tracking_id == tracking_id => queue.active = None,
            _ => return, // removed while the job was running
        }

        let mut history_to_save = None;
        {
            let mut state = self.state();
            let state = &mut *state;
            if matches!(job, Job::Update | Job::RefreshData) {
                state.last_pull = Some(LastPull {
                    symbol: symbol.to_owned(),
                    time: Local::now().time(),
                    ok: result.is_ok(),
                });
            }
            let Some(stock) = state.stocks.iter_mut().find(|s| s.symbol == symbol) else {
                return;
            };
            let message = match result {
                Ok(result) => {
                    stock.closes = result.closes;
                    if let Some(history) = result.history {
                        stock.history = history;
                    }
                    if let Some(prediction) = result.prediction {
                        let now = Local::now()
                            .naive_local()
                            .with_nanosecond(0)
                            .expect("valid time");
                        if stock.archive_prediction(now) {
                            history_to_save = Some(stock.history.clone());
                        }
                        stock.prediction = Some(prediction);
                        stock.status = StockStatus::Ready;
                    }
                    match job {
                        Job::Train => {
                            state.status = format!("Ready — {symbol} complete");
                            format!("✔ {symbol} trained and predicted")
                        }
                        Job::Predict => {
                            state.status = "Ready".into();
                            format!("✔ {symbol} predictions refreshed")
                        }
                        Job::Update => {
                            state.status = "Ready".into();
                            format!("✔ {symbol} adaptively updated")
                        }
                        Job::RefreshData => format!("✔ {symbol} stock data refreshed"),
                    }
                }
                Err(err) => {
                    state.status = "Ready".into();
                    match job {
                        Job::Train => {
                            stock.status = StockStatus::Error(err.clone());
                            format!("✖ {symbol}: {err}")
                        }
                        Job::Predict => format!("✖ {symbol} predict error: {err}"),
                        Job::Update => format!("✖ {symbol} update error: {err}"),
                        Job::RefreshData => format!("✖ {symbol} data refresh error: {err}"),
                    }
                }
            };
            state.log(message);
        }

        if let Some(entries) = history_to_save {
            self.request(
                "save_history",
                &json!({"symbol": symbol, "entries": entries}),
                Pending::SaveHistory {
                    symbol: symbol.to_owned(),
                },
            );
        }
        self.start_next_job(symbol);
    }

    // ── Exports and scores ──────────────────────────────────────────────

    fn export_predictions(&mut self, manual: bool) {
        let symbols = self.symbols();
        self.request(
            "write_predictions",
            &json!({"symbols": symbols}),
            Pending::WritePredictions { manual },
        );
    }

    fn request_scores(&mut self, symbols: Vec<String>, purpose: ScorePurpose) {
        self.request(
            "score_inputs",
            &json!({"symbols": symbols}),
            Pending::ScoreInputs(purpose),
        );
    }

    fn score_inputs_ready(
        &mut self,
        purpose: ScorePurpose,
        result: Result<Map<String, Value>, String>,
    ) {
        let reports: Result<Vec<ScoreReport>, String> = result.and_then(|inputs| {
            let state = self.state();
            let today = Local::now().date_naive();
            inputs
                .into_iter()
                .map(|(symbol, value)| {
                    let inputs: ScoreInputs = parse(value)?;
                    let live = state.stock(&symbol).map_or(&[][..], |s| &s.history);
                    let history =
                        scoring::merge_history([&inputs.excel_history, &inputs.csv_history, live]);
                    Ok(scoring::score(&symbol, &history, &inputs.closes, today))
                })
                .collect()
        });
        let reports = match reports {
            Ok(reports) => reports,
            Err(err) => return self.export_failed("score", purpose, &err),
        };

        if let ScorePurpose::View = purpose {
            let mut state = self.state();
            for report in reports {
                if report.rows.is_empty() {
                    let text = format!("{} has no archived predictions yet.", report.symbol);
                    state
                        .dialogs
                        .push_back(Dialog::new("No predictions to score", text));
                } else {
                    state.score = Some(report);
                }
            }
            drop(state);
            // Keep the workbook in step with what is on screen.
            self.request_scores(self.symbols(), ScorePurpose::AutoExport);
        } else {
            let sheets: Map<String, Value> = reports
                .iter()
                .map(|r| (r.symbol.clone(), scoring::sheet_rows(r)))
                .collect();
            self.request(
                "write_scores",
                &json!({"sheets": sheets}),
                Pending::WriteScores(purpose),
            );
        }
    }

    fn scores_written(&mut self, purpose: ScorePurpose, result: Result<String, String>) {
        match (result, purpose) {
            (Ok(path), ScorePurpose::ManualExport { migrated }) => {
                let mut text = format!("Scores saved to\n{path}");
                if migrated > 0 {
                    text += &format!(
                        "\n\n({migrated} legacy row(s) migrated from stock_predictions.xlsx)"
                    );
                }
                self.state()
                    .dialogs
                    .push_back(Dialog::new("Export finished", text));
            }
            (Ok(_), _) => {}
            (Err(err), purpose) => self.export_failed("score", purpose, &err),
        }
    }

    /// Report a failed export: in a dialog if the user asked for it, else in the log.
    fn export_failed(&self, what: &str, purpose: ScorePurpose, err: &str) {
        if let ScorePurpose::AutoExport = purpose {
            self.log(format!("Auto-export {what} error: {err}"));
        } else {
            self.state()
                .dialogs
                .push_back(Dialog::new("Export failed", err));
        }
    }

    // ── Worker messages ─────────────────────────────────────────────────

    fn request(&mut self, method: &str, params: &Value, pending: Pending) {
        // Without a worker, or on a broken pipe, the exit handler tells the user.
        let Some(worker) = &mut self.worker else {
            return;
        };
        match worker.request(method, params) {
            Ok(id) => {
                self.pending.insert(id, pending);
            }
            Err(err) => eprintln!("could not reach the Python worker: {err}"),
        }
    }

    fn handle_worker(&mut self, message: WorkerMessage) {
        match message {
            WorkerMessage::Log(message) => self.log(message),
            WorkerMessage::Status(status) => self.state().status = status,
            WorkerMessage::Exited(status) => self.worker_exited(&status),
            WorkerMessage::Response { id, result } => {
                if let Some(pending) = self.pending.remove(&id) {
                    self.handle_response(pending, result);
                }
            }
        }
    }

    fn worker_exited(&mut self, status: &str) {
        // A startup failure has already been reported, and closed the worker itself.
        if self.worker.take().is_none() {
            return;
        }
        self.pending.clear();
        self.schedule = None;
        self.state().phase = Phase::startup();
        self.fail_startup(format!(
            "The Python worker stopped unexpectedly ({status})."
        ));
    }

    fn handle_response(&mut self, pending: Pending, result: Result<Value, String>) {
        match pending {
            Pending::CheckPackages => self.packages_checked(result.and_then(parse)),
            Pending::EnsureFiles => self.files_checked(result.and_then(parse)),
            Pending::StrategyCatalog(items) => {
                self.catalog_received(items, result.and_then(parse));
            }
            Pending::Evaluation(id) if id == self.evaluation_id => {
                self.state().evaluation = Some(result.and_then(parse));
            }
            Pending::Evaluation(_) => {}
            Pending::Job {
                symbol,
                tracking_id,
                job,
            } => {
                self.job_finished(&symbol, tracking_id, job, result.and_then(parse));
            }
            Pending::SaveHistory { symbol } => {
                if let Err(err) = result {
                    self.log(format!(
                        "Warning: could not save history for {symbol}: {err}"
                    ));
                }
            }
            Pending::MigrateScores => match result.and_then(parse) {
                Ok(migrated) => {
                    let purpose = ScorePurpose::ManualExport { migrated };
                    self.request_scores(self.symbols(), purpose);
                }
                Err(err) => self
                    .state()
                    .dialogs
                    .push_back(Dialog::new("Export failed", err)),
            },
            Pending::ScoreInputs(purpose) => {
                self.score_inputs_ready(purpose, result.and_then(parse));
            }
            Pending::WriteScores(purpose) => self.scores_written(purpose, result.and_then(parse)),
            Pending::WritePredictions { manual } => match (result.and_then(parse), manual) {
                (Ok(path), true) => {
                    let path: String = path;
                    let text = format!("Predictions saved to\n{path}");
                    self.state()
                        .dialogs
                        .push_back(Dialog::new("Export finished", text));
                }
                (Ok(_), false) => {}
                (Err(err), true) => self
                    .state()
                    .dialogs
                    .push_back(Dialog::new("Export failed", err)),
                (Err(err), false) => self.log(format!("Auto-export predictions error: {err}")),
            },
        }
    }

    // ── Schedule ────────────────────────────────────────────────────────

    fn run_schedule(&mut self) {
        let now = Instant::now();
        let Some(schedule) = &mut self.schedule else {
            return;
        };
        let update = take_due(&mut schedule.update, UPDATE_INTERVAL, now);
        let predict = take_due(&mut schedule.predict, PREDICT_INTERVAL, now);
        let data = take_due(&mut schedule.data, DATA_INTERVAL, now);
        let export = take_due(&mut schedule.export, EXPORT_INTERVAL, now);
        let turn = schedule.next_symbol;
        if update {
            schedule.next_symbol = turn.wrapping_add(1);
        }

        // Training fails when prices cannot be fetched, so try again once in a while.
        if predict {
            let failed: Vec<String> = self
                .state()
                .stocks
                .iter()
                .filter(|s| matches!(s.status, StockStatus::Error(_)))
                .map(|s| s.symbol.clone())
                .collect();
            for symbol in failed {
                self.enqueue(&symbol, Job::Train);
            }
        }

        // Other automatic jobs only concern trained symbols, and never pile up behind running ones.
        let trained: Vec<String> = self
            .state()
            .stocks
            .iter()
            .filter(|s| s.prediction.is_some())
            .map(|s| s.symbol.clone())
            .collect();
        if trained.is_empty() {
            return;
        }
        if update {
            let symbol = &trained[turn % trained.len()];
            if self.queues.get(symbol).is_some_and(|q| q.active.is_none()) {
                self.enqueue(symbol, Job::Update);
            }
        }
        for (due, job) in [(predict, Job::Predict), (data, Job::RefreshData)] {
            if due {
                trained.iter().for_each(|symbol| self.enqueue(symbol, job));
            }
        }
        if export {
            self.export_predictions(false);
            self.request_scores(self.symbols(), ScorePurpose::AutoExport);
        }
    }
}

fn parse<T: DeserializeOwned>(value: Value) -> Result<T, String> {
    serde_json::from_value(value).map_err(|err| format!("unexpected worker response: {err}"))
}
