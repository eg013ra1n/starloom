//! The command's logs (P2-R19): a `tracing` registry with a stderr layer filtered by `-v`, and a JSON layer into
//! `<work>/logs/<UTC stamp>-<command>.jsonl` that always takes `debug` for starloom and its two engines.

use std::fs::{File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use anyhow::{bail, Context, Result};
use chrono::{DateTime, Utc};
use tracing_subscriber::filter::{EnvFilter, LevelFilter, Targets};
use tracing_subscriber::layer::SubscriberExt;
use tracing_subscriber::util::SubscriberInitExt;
use tracing_subscriber::Layer;

/// The folder of the logs under the working folder.
pub const LOGS_DIR: &str = "logs";

/// The stderr filter for `-v` given `verbose` times: `warn`, `info`, `debug`.
pub fn stderr_level(verbose: u8) -> &'static str {
    match verbose {
        0 => "warn",
        1 => "info",
        _ => "debug",
    }
}

/// The stderr filter directives: the level, and the two targets whose events are lines already printed on stderr (a
/// stage's user warning, which its progress sink prints, and the command's own `error:`, `note:` and `warning:`).
fn stderr_filter(verbose: u8) -> String {
    format!(
        "{},{}=off,{}=off",
        stderr_level(verbose),
        crate::pipeline::USER_WARNING_TARGET,
        crate::cli::out::PRINTED_TARGET
    )
}

/// The log file name for a command started at `started`: `<%Y%m%dT%H%M%S%.3fZ>-<command>.jsonl`, with `-<n>` before the
/// extension for the n-th attempt after a clash (`n` 2 and up).
fn file_name(started: DateTime<Utc>, command: &str, attempt: u32) -> String {
    let stamp = started.format("%Y%m%dT%H%M%S%.3fZ");
    if attempt <= 1 {
        format!("{stamp}-{command}.jsonl")
    } else {
        format!("{stamp}-{command}-{attempt}.jsonl")
    }
}

/// Creates the command's log file in `<work>/logs/` (made when missing), opened with `create_new`: a clash with another
/// command started in the same millisecond adds `-2`, `-3`, ... Returns the open file and its absolute path.
pub fn open_log(work_dir: &Path, command: &str, started: DateTime<Utc>) -> Result<(File, PathBuf)> {
    let dir = work_dir.join(LOGS_DIR);
    std::fs::create_dir_all(&dir).with_context(|| format!("cannot create {}", dir.display()))?;
    for attempt in 1..=1000 {
        let path = dir.join(file_name(started, command, attempt));
        match OpenOptions::new().write(true).create_new(true).open(&path) {
            Ok(file) => return Ok((file, path)),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e).with_context(|| format!("cannot create the log file {}", path.display())),
        }
    }
    bail!("cannot find a free log file name in {}", dir.display())
}

/// Where the file layer's lines go: held in memory only until the command is past its refusals (it has read its inputs
/// and its first stage starts: [`crate::cli`]), then into the log file and streamed there line by line, or dropped when
/// the command leaves no folder behind. A clone shares the one destination.
#[derive(Clone)]
pub struct LogSink(Arc<Mutex<SinkState>>);

enum SinkState {
    /// Lines so far, not yet written anywhere.
    Held(Vec<u8>),
    File(File),
    Dropped,
}

impl Default for LogSink {
    fn default() -> Self {
        Self::new()
    }
}

impl LogSink {
    /// A sink that holds what it is given.
    pub fn new() -> Self {
        Self(Arc::new(Mutex::new(SinkState::Held(Vec::new()))))
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, SinkState> {
        // A panic while a line was being written leaves the sink usable: the lines are only text.
        self.0.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Writes what was held into `file` and sends every later line there too.
    pub fn flush_into(&self, mut file: File) -> std::io::Result<()> {
        let mut state = self.lock();
        if let SinkState::Held(held) = &*state {
            file.write_all(held)?;
        }
        *state = SinkState::File(file);
        Ok(())
    }

    /// Drops what was held and every later line: the command leaves no log.
    pub fn discard(&self) {
        *self.lock() = SinkState::Dropped;
    }
}

impl Write for LogSink {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        match &mut *self.lock() {
            SinkState::Dropped => Ok(buf.len()),
            SinkState::Held(held) => {
                held.extend_from_slice(buf);
                Ok(buf.len())
            }
            SinkState::File(f) => f.write(buf),
        }
    }

    /// One event is one `write_all` of the file layer: the lock is held for all of it, so the lines of two threads
    /// never interleave, even when the file takes a line in more than one `write`.
    fn write_all(&mut self, buf: &[u8]) -> std::io::Result<()> {
        match &mut *self.lock() {
            SinkState::Dropped => Ok(()),
            SinkState::Held(held) => {
                held.extend_from_slice(buf);
                Ok(())
            }
            SinkState::File(f) => f.write_all(buf),
        }
    }

    fn flush(&mut self) -> std::io::Result<()> {
        match &mut *self.lock() {
            SinkState::File(f) => f.flush(),
            _ => Ok(()),
        }
    }
}

/// Installs the process's `tracing` subscriber: a compact `fmt` layer on stderr (`EnvFilter` from `-v`), and, when
/// `sink` is given, a JSON layer into it at `debug` for the targets `starloom`, `astroimage` and `solvemyastro`. A
/// second call in the same process leaves the first subscriber in place.
pub fn init(verbose: u8, sink: Option<LogSink>) {
    let stderr = tracing_subscriber::fmt::layer()
        .with_writer(std::io::stderr)
        .with_ansi(false)
        .with_target(false)
        .without_time()
        .with_filter(EnvFilter::new(stderr_filter(verbose)));
    let json = sink.map(file_layer);
    let _ = tracing_subscriber::registry().with(stderr).with(json).try_init();
}

/// The JSON layer into `sink`: `debug` for the targets `starloom`, `astroimage` and `solvemyastro`.
pub(crate) fn file_layer<S>(sink: LogSink) -> impl Layer<S>
where
    S: tracing::Subscriber + for<'a> tracing_subscriber::registry::LookupSpan<'a>,
{
    tracing_subscriber::fmt::layer().json().with_writer(move || sink.clone()).with_filter(
        Targets::new()
            .with_target("starloom", LevelFilter::DEBUG)
            .with_target("astroimage", LevelFilter::DEBUG)
            .with_target("solvemyastro", LevelFilter::DEBUG),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::TimeZone;

    #[test]
    fn the_name_has_milliseconds_and_a_clash_adds_a_counter() {
        let t = Utc.with_ymd_and_hms(2026, 11, 25, 10, 9, 8).unwrap() + chrono::Duration::milliseconds(45);
        assert_eq!(file_name(t, "measure", 1), "20261125T100908.045Z-measure.jsonl");
        assert_eq!(file_name(t, "measure", 2), "20261125T100908.045Z-measure-2.jsonl");
        assert_eq!(file_name(t, "measure", 3), "20261125T100908.045Z-measure-3.jsonl");
    }

    #[test]
    fn two_commands_in_one_millisecond_get_two_files() {
        let dir = tempfile::tempdir().unwrap();
        let t = Utc::now();
        let (_a, pa) = open_log(dir.path(), "stack", t).unwrap();
        let (_b, pb) = open_log(dir.path(), "stack", t).unwrap();
        assert_ne!(pa, pb);
        assert!(pb.file_name().unwrap().to_string_lossy().ends_with("-stack-2.jsonl"));
    }

    #[test]
    fn stderr_leaves_out_the_lines_it_already_printed() {
        let filter = stderr_filter(1);
        assert!(filter.starts_with("info,"), "{filter}");
        assert!(filter.contains("starloom::user_warning=off") && filter.contains("starloom::cli::printed=off"), "{filter}");
        assert!(EnvFilter::try_new(&filter).is_ok());
    }

    #[test]
    fn a_sink_holds_its_lines_until_a_file_takes_them_or_drops_them() {
        let dir = tempfile::tempdir().unwrap();
        let mut sink = LogSink::new();
        sink.write_all(b"one\n").unwrap();
        let (file, path) = open_log(dir.path(), "stack", Utc::now()).unwrap();
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "", "nothing is written before the sink is flushed");
        sink.flush_into(file).unwrap();
        sink.write_all(b"two\n").unwrap();
        sink.flush().unwrap();
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "one\ntwo\n");

        let dropped = LogSink::new();
        let mut writer = dropped.clone();
        writer.write_all(b"never seen\n").unwrap();
        dropped.discard();
        writer.write_all(b"nor this\n").unwrap();
        let (file, path) = open_log(dir.path(), "measure", Utc::now()).unwrap();
        dropped.flush_into(file).unwrap();
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "", "a dropped sink holds nothing to flush");
    }

    /// A subscriber that only writes the file layer into `sink`, for a test that must not depend on the process's one.
    fn local_subscriber(sink: &LogSink) -> impl tracing::Subscriber + Send + Sync {
        tracing_subscriber::registry().with(file_layer(sink.clone()))
    }

    #[test]
    fn once_a_file_takes_the_sink_every_event_is_in_it_at_once() {
        let dir = tempfile::tempdir().unwrap();
        let sink = LogSink::new();
        let (file, path) = open_log(dir.path(), "stack", Utc::now()).unwrap();
        tracing::subscriber::with_default(local_subscriber(&sink), || {
            tracing::info!(target: "starloom::test", "held line");
            assert_eq!(std::fs::read_to_string(&path).unwrap(), "", "before the file is given the line is held");
            sink.flush_into(file).unwrap();
            let after_flush = std::fs::read_to_string(&path).unwrap();
            assert!(after_flush.contains("held line"), "{after_flush}");
            tracing::info!(target: "starloom::test", "streamed line");
            // The command is still running: nothing was flushed or closed, and the line is in the file.
            let streaming = std::fs::read_to_string(&path).unwrap();
            assert!(streaming.contains("held line") && streaming.contains("streamed line"), "{streaming}");
        });
    }

    #[test]
    fn lines_from_several_threads_never_interleave() {
        let dir = tempfile::tempdir().unwrap();
        let sink = LogSink::new();
        let (file, path) = open_log(dir.path(), "stack", Utc::now()).unwrap();
        sink.flush_into(file).unwrap();
        let dispatch = tracing::Dispatch::new(local_subscriber(&sink));
        let (threads, per_thread) = (8usize, 200usize);
        std::thread::scope(|scope| {
            for t in 0..threads {
                let dispatch = dispatch.clone();
                scope.spawn(move || {
                    tracing::dispatcher::with_default(&dispatch, || {
                        let pad = "x".repeat(2000);
                        for i in 0..per_thread {
                            tracing::info!(target: "starloom::test", thread = t, n = i, pad = %pad, "many threads");
                        }
                    });
                });
            }
        });
        let text = std::fs::read_to_string(&path).unwrap();
        let mut count = 0;
        for line in text.lines() {
            let v: serde_json::Value = serde_json::from_str(line).unwrap_or_else(|e| panic!("not one JSON event: {e}: {line:.200}"));
            assert_eq!(v["fields"]["message"], "many threads");
            count += 1;
        }
        assert_eq!(count, threads * per_thread);
    }

    #[test]
    fn the_stderr_level_follows_v() {
        assert_eq!([0, 1, 2, 5].map(stderr_level), ["warn", "info", "debug", "debug"]);
    }
}
