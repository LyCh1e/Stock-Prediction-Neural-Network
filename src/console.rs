//! The Windows release build has no console window. What would be printed there goes to a log
//! file next to the app instead, and problems at startup are shown in a message box.
//! Everywhere else, output goes to the terminal as usual.

/// Whether this build runs without a console.
pub const HIDDEN: bool = cfg!(all(windows, not(debug_assertions)));
pub const LOG_FILE: &str = "app.log";

use std::{
    fs::{self, File},
    io::Write,
    panic,
    path::Path,
    process::{Command, Stdio},
};

/// Start a new log and record crashes of the app in it.
pub fn start_log(project_dir: &Path) {
    if !HIDDEN {
        return;
    }
    let path = project_dir.join(LOG_FILE);
    let _ = fs::write(&path, "");
    panic::set_hook(Box::new(move |info| {
        if let Some(mut log) = open_log(&path) {
            let _ = writeln!(log, "The app crashed: {info}");
        }
    }));
}

/// Keep a child process from opening a console, and send its errors to the log.
pub fn hide(command: &mut Command, project_dir: &Path) {
    if !HIDDEN {
        return;
    }
    // The worker cannot start without a valid stderr, so discard it if the log cannot be opened.
    command.stderr(open_log(&project_dir.join(LOG_FILE)).map_or_else(Stdio::null, Stdio::from));
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        command.creation_flags(CREATE_NO_WINDOW);
    }
}

/// Tell the user why the app cannot start.
pub fn show_error(message: &str) {
    eprintln!("{message}");
    #[cfg(windows)]
    if HIDDEN {
        message_box(message);
    }
}

fn open_log(path: &Path) -> Option<File> {
    File::options().create(true).append(true).open(path).ok()
}

#[cfg(windows)]
fn message_box(message: &str) {
    use std::{ffi::c_void, ptr};

    #[link(name = "user32")]
    unsafe extern "system" {
        fn MessageBoxW(owner: *mut c_void, text: *const u16, caption: *const u16, kind: u32)
        -> i32;
    }
    const MB_ICONERROR: u32 = 0x10;
    let wide = |text: &str| -> Vec<u16> { text.encode_utf16().chain([0]).collect() };
    let (text, caption) = (wide(message), wide("Stock Price Predictor"));
    // SAFETY: both strings end with a zero and outlive the call; no owner window is allowed.
    unsafe {
        MessageBoxW(
            ptr::null_mut(),
            text.as_ptr(),
            caption.as_ptr(),
            MB_ICONERROR,
        );
    }
}
