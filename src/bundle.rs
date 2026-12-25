//! The Python part inside `StockPredictor.exe`. `build.ps1` appends a zip archive to the program
//! with a complete Python in `python/` and the worker in `app/`. It is unpacked to the user's
//! local application data the first time a version of the app needs it.

use std::{
    collections::HashSet,
    env,
    fs::{self, File},
    io::{self, BufReader, Read},
    path::{Path, PathBuf},
    process,
};

use zip::ZipArchive;

use crate::worker::SCRIPT;

const PREFIX: &str = "runtime-";
const PARTIAL_PREFIX: &str = "partial-";

type Archive = ZipArchive<BufReader<File>>;

/// The unpacked files.
pub struct Runtime {
    pub python: PathBuf,
    pub script: PathBuf,
}

impl Runtime {
    fn at(dir: &Path) -> Self {
        Self {
            python: dir.join("python/python.exe"),
            script: dir.join("app").join(SCRIPT),
        }
    }
}

/// Whether this program has the Python part inside.
pub fn exists() -> bool {
    open().is_some()
}

/// The Python part of this program, if it has one. `on_unpack` is called before unpacking it,
/// which takes a while.
pub fn runtime(on_unpack: impl FnOnce()) -> io::Result<Option<Runtime>> {
    let Some(mut archive) = open() else {
        return Ok(None);
    };
    let parent = env::var_os("LOCALAPPDATA")
        .map(|dir| PathBuf::from(dir).join("StockPredictor"))
        .ok_or_else(|| io::Error::other("LOCALAPPDATA is not set"))?;
    unpack(&mut archive, &parent, on_unpack).map(|dir| Some(Runtime::at(&dir)))
}

fn open() -> Option<Archive> {
    let file = File::open(env::current_exe().ok()?).ok()?;
    let archive = ZipArchive::new(BufReader::new(file)).ok()?;
    archive.index_for_name(&format!("app/{SCRIPT}"))?;
    Some(archive)
}

/// Unpack into a folder of `parent` named after the contents, unless that is already there.
fn unpack(archive: &mut Archive, parent: &Path, on_unpack: impl FnOnce()) -> io::Result<PathBuf> {
    let name = format!("{PREFIX}{:016x}", fingerprint(archive)?);
    let dir = parent.join(&name);
    if dir.is_dir() {
        return Ok(dir);
    }
    on_unpack();

    // Unpack under another name first, so that an interrupted start leaves nothing half done.
    let partial = parent.join(format!("{PARTIAL_PREFIX}{}", process::id()));
    if partial.exists() {
        fs::remove_dir_all(&partial)?;
    }
    fs::create_dir_all(&partial)?;
    let unpacked = extract(archive, &partial).and_then(|()| fs::rename(&partial, &dir));
    if let Err(err) = unpacked {
        let _ = fs::remove_dir_all(&partial);
        // Another copy of the app may have been faster.
        if !dir.is_dir() {
            return Err(err);
        }
    }
    remove_old(parent, &name);
    Ok(dir)
}

/// `ZipArchive::extract` checks every folder again for every file, which is slow on Windows.
fn extract(archive: &mut Archive, target: &Path) -> io::Result<()> {
    let mut created = HashSet::new();
    for index in 0..archive.len() {
        let mut file = archive.by_index(index).map_err(io::Error::other)?;
        let name = file
            .enclosed_name()
            .ok_or_else(|| io::Error::other("the archive has an unsafe file name"))?;
        let path = target.join(name);
        if let Some(folder) = path.parent()
            && created.insert(folder.to_path_buf())
        {
            fs::create_dir_all(folder)?;
        }
        let mut contents = Vec::with_capacity(file.size() as usize);
        file.read_to_end(&mut contents)?;
        fs::write(path, contents)?;
    }
    Ok(())
}

/// Changes whenever a file in the archive does (FNV-1a over the names and checksums).
fn fingerprint(archive: &mut Archive) -> io::Result<u64> {
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    for index in 0..archive.len() {
        let file = archive.by_index_raw(index).map_err(io::Error::other)?;
        let name = file.name().map_err(io::Error::other)?;
        for byte in name.bytes().chain(file.crc32().to_le_bytes()) {
            hash = (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3);
        }
    }
    Ok(hash)
}

/// Remove what earlier versions and interrupted starts unpacked. Windows refuses to rename a folder that is in use, so
/// a version that is still running keeps its files.
fn remove_old(parent: &Path, current: &str) {
    for entry in fs::read_dir(parent).into_iter().flatten().flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        let ours = [PREFIX, PARTIAL_PREFIX].iter().any(|p| name.starts_with(p));
        if ours && name != current {
            let old = parent.join(format!("old-{name}"));
            if fs::rename(entry.path(), &old).is_ok() {
                let _ = fs::remove_dir_all(old);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::io::Write;

    use zip::{ZipWriter, write::SimpleFileOptions};

    use super::*;

    /// A stand-in for the program with an archive behind it.
    fn program(path: &Path, script: &str) -> Archive {
        let mut zip = ZipWriter::new(io::Cursor::new(Vec::new()));
        for (name, text) in [("python/python.exe", "python"), ("app/worker.py", script)] {
            zip.start_file(name, SimpleFileOptions::default()).unwrap();
            zip.write_all(text.as_bytes()).unwrap();
        }
        let mut bytes = b"MZ the program itself".to_vec();
        bytes.extend(zip.finish().unwrap().into_inner());
        fs::write(path, bytes).unwrap();
        ZipArchive::new(BufReader::new(File::open(path).unwrap())).unwrap()
    }

    /// Unpack the file named in BUNDLE, to measure how long it takes.
    #[test]
    #[ignore = "needs a finished build"]
    fn unpacks_a_build() {
        let file = File::open(env::var_os("BUNDLE").unwrap()).unwrap();
        let mut archive = ZipArchive::new(BufReader::new(file)).unwrap();
        let parent = env::temp_dir().join(format!("stock-predictor-build-{}", process::id()));
        let start = std::time::Instant::now();
        unpack(&mut archive, &parent, || ()).unwrap();
        println!("{} files in {:?}", archive.len(), start.elapsed());
        fs::remove_dir_all(parent).unwrap();
    }

    #[test]
    fn unpacks_once_and_replaces_older_versions() {
        let parent = env::temp_dir().join(format!("stock-predictor-test-{}", process::id()));
        fs::create_dir_all(&parent).unwrap();
        let exe = parent.join("app.exe");

        let mut first = program(&exe, "one");
        let mut unpacked = false;
        let dir = unpack(&mut first, &parent, || unpacked = true).unwrap();
        assert!(unpacked);
        assert_eq!(fs::read_to_string(Runtime::at(&dir).script).unwrap(), "one");
        let again = unpack(&mut first, &parent, || panic!("already unpacked")).unwrap();
        assert_eq!(again, dir);

        let newer = unpack(&mut program(&exe, "two"), &parent, || ()).unwrap();
        assert_eq!(
            fs::read_to_string(Runtime::at(&newer).script).unwrap(),
            "two"
        );
        assert!(Runtime::at(&newer).python.is_file());
        assert!(!dir.exists());
        fs::remove_dir_all(parent).unwrap();
    }
}
