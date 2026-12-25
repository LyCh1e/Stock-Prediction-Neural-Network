//! Client for the Python worker process (`worker.py`): one JSON object per line over its stdio.

use std::{
    env,
    ffi::OsString,
    io::{self, BufRead, BufReader, Write},
    iter,
    path::Path,
    process::{Child, ChildStdin, Command, Stdio},
    thread,
};

use serde::Deserialize;
use serde_json::{Value, json};

use crate::{bundle, console};

pub const SCRIPT: &str = "worker.py";
/// Overrides which Python interpreter runs the worker.
pub const PYTHON_ENV: &str = "STOCK_PREDICTOR_PYTHON";

#[derive(Debug)]
pub enum WorkerMessage {
    Response {
        id: u64,
        result: Result<Value, String>,
    },
    Log(String),
    Status(String),
    /// The process ended; no further messages will arrive.
    Exited(String),
}

#[derive(Deserialize)]
struct RawMessage {
    id: Option<u64>,
    #[serde(default)]
    result: Value,
    error: Option<String>,
    event: Option<String>,
    message: Option<String>,
}

impl RawMessage {
    fn into_message(self) -> Option<WorkerMessage> {
        if let Some(id) = self.id {
            let result = self.error.map_or(Ok(self.result), Err);
            return Some(WorkerMessage::Response { id, result });
        }
        let text = self.message?;
        match self.event?.as_str() {
            "log" => Some(WorkerMessage::Log(text)),
            "status" => Some(WorkerMessage::Status(text)),
            _ => None,
        }
    }
}

/// A running worker. Dropping it closes the worker's stdin, which makes it exit on its own
/// once no data file is being written.
pub struct Worker {
    stdin: ChildStdin,
    next_id: u64,
}

impl Worker {
    /// Start the worker in `project_dir`; `on_message` is called from a reader thread.
    /// `on_unpack` is called if the Python part of the app has to be unpacked first.
    pub fn spawn(
        project_dir: &Path,
        on_unpack: impl FnOnce(),
        on_message: impl Fn(WorkerMessage) + Send + 'static,
    ) -> Result<Self, String> {
        let mut child = spawn_python(project_dir, on_unpack)?;
        let stdin = child.stdin.take().expect("stdin is piped");
        let stdout = child.stdout.take().expect("stdout is piped");

        thread::spawn(move || {
            for line in BufReader::new(stdout).lines() {
                let Ok(line) = line else { break };
                match serde_json::from_str::<RawMessage>(&line) {
                    Ok(raw) => raw.into_message().into_iter().for_each(&on_message),
                    Err(err) => eprintln!("invalid worker message ({err}): {line}"),
                }
            }
            let mut status = child
                .wait()
                .map_or_else(|e| e.to_string(), |s| s.to_string());
            if console::HIDDEN {
                status += &format!(", details in {}", console::LOG_FILE);
            }
            on_message(WorkerMessage::Exited(status));
        });
        Ok(Self { stdin, next_id: 0 })
    }

    /// Send a request and return the id its response will carry.
    pub fn request(&mut self, method: &str, params: &Value) -> io::Result<u64> {
        self.next_id += 1;
        let request = json!({"id": self.next_id, "method": method, "params": params});
        self.stdin.write_all(format!("{request}\n").as_bytes())?;
        self.stdin.flush()?;
        Ok(self.next_id)
    }
}

/// Launch the first interpreter that exists: explicit override, project venv, the one inside the
/// app, then PATH. The script inside the app is used if there is none in the project directory.
fn spawn_python(project_dir: &Path, on_unpack: impl FnOnce()) -> Result<Child, String> {
    let chosen = env::var_os(PYTHON_ENV);
    let venv = project_dir.join(if cfg!(windows) {
        ".venv/Scripts/python.exe"
    } else {
        ".venv/bin/python"
    });
    let mut script = project_dir.join(SCRIPT);
    let mut bundled = None;
    if !script.is_file() || (chosen.is_none() && !venv.is_file()) {
        let runtime = bundle::runtime(on_unpack)
            .map_err(|err| format!("Could not unpack the Python part of the app: {err}"))?;
        if let Some(runtime) = runtime {
            if !script.is_file() {
                script = runtime.script;
            }
            bundled = Some(runtime.python);
        }
    }

    let on_path: &[&str] = if cfg!(windows) {
        &["python", "py"]
    } else {
        &["python3", "python"]
    };
    let candidates: Vec<OsString> = match chosen {
        Some(python) => vec![python],
        None => iter::once(venv)
            .chain(bundled)
            .map(OsString::from)
            .chain(on_path.iter().map(OsString::from))
            .collect(),
    };

    for python in &candidates {
        let mut command = Command::new(python);
        command
            .arg("-u")
            .arg(&script)
            .current_dir(project_dir)
            .env("PYTHONUTF8", "1")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped());
        console::hide(&mut command, project_dir);
        match command.spawn() {
            Ok(child) => return Ok(child),
            Err(err) if err.kind() == io::ErrorKind::NotFound => {}
            Err(err) => return Err(format!("Could not start {}: {err}", python.display())),
        }
    }
    let tried: Vec<_> = candidates.iter().map(|c| c.display().to_string()).collect();
    Err(format!(
        "Python was not found (tried {}). Install Python 3.9+ or set {PYTHON_ENV}.",
        tried.join(", ")
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(line: &str) -> Option<WorkerMessage> {
        serde_json::from_str::<RawMessage>(line)
            .unwrap()
            .into_message()
    }

    #[test]
    fn parses_responses_and_events() {
        assert!(matches!(
            parse(r#"{"id": 3, "result": null}"#),
            Some(WorkerMessage::Response {
                id: 3,
                result: Ok(Value::Null)
            })
        ));
        assert!(matches!(
            parse(r#"{"id": 4, "error": "boom"}"#),
            Some(WorkerMessage::Response { id: 4, result: Err(e) }) if e == "boom"
        ));
        assert!(matches!(
            parse(r#"{"event": "log", "message": "hi"}"#),
            Some(WorkerMessage::Log(m)) if m == "hi"
        ));
        assert!(parse(r#"{"event": "unknown", "message": "hi"}"#).is_none());
    }
}
