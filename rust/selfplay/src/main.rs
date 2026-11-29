//! Self-play worker launched and supervised by `rgo-client` over local pipes.
//! Run it directly to debug the worker and its pipe protocol.

use rgo_engine::{game, inference, search};
use rgo_protocol::ShutdownSignals;
use std::{env, fs, future::Future, io, path::Path, process};
use tokio::{sync::watch, task::JoinSet};

use config::SelfPlayConfig;

/// Change this one value to reproduce or vary all self-play randomness.
const RNG_SEED: u64 = 0;

mod chunk_encoder;
mod chunk_writer;
mod config;
mod control;
mod game_records;
mod orchestrator;
mod params;
mod worker;

const USAGE: &str = "Usage: rgo-selfplay <config.toml> <selfplay-dir>\n\
    Normally launched by rgo-client. Run directly to debug the worker.";

fn main() {
    let mut args = env::args_os().skip(1);
    let Some(path) = args.next() else {
        eprintln!("{USAGE}");
        process::exit(2);
    };
    if path == "--help" || path == "-h" {
        println!("{USAGE}");
        return;
    }

    let Some(selfplay_dir) = args.next() else {
        eprintln!("{USAGE}");
        process::exit(2);
    };
    if selfplay_dir.is_empty() || args.next().is_some() {
        eprintln!("{USAGE}");
        process::exit(2);
    }
    let config = SelfPlayConfig::load(Path::new(&path)).unwrap_or_else(|error| fatal(error));
    let runtime = build_runtime()
        .unwrap_or_else(|error| fatal(format!("could not start Tokio runtime: {error}")));
    if let Err(error) = runtime.block_on(run(config, Path::new(&selfplay_dir))) {
        // The orchestrator returns promptly on failure and may leave worker
        // threads active. Exit before dropping the runtime or waiting for them.
        fatal(error);
    }
}

fn build_runtime() -> io::Result<tokio::runtime::Runtime> {
    // block_on runs orchestration on the calling thread. A separate runtime
    // worker keeps signal handling and filesystem tasks alive during model load.
    tokio::runtime::Builder::new_multi_thread()
        .worker_threads(1)
        .enable_all()
        .build()
}

fn fatal(error: impl std::fmt::Display) -> ! {
    eprintln!("rgo-selfplay: {error}");
    process::exit(1);
}

async fn run(config: SelfPlayConfig, selfplay_dir: &Path) -> Result<(), String> {
    let selfplay_dir = rgo_fs::prepare_directory(selfplay_dir).map_err(|error| {
        format!(
            "could not prepare output directory {}: {error}",
            selfplay_dir.display()
        )
    })?;
    // The child owns this lock through its entire drain, even if its parent dies.
    let _output_lock = fs::File::options()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(selfplay_dir.join(".selfplay.lock"))
        .map_err(|error| error.to_string())?;
    _output_lock
        .try_lock()
        .map_err(|error| format!("self-play output directory is already in use: {error}"))?;
    let chunks_dir = rgo_fs::prepare_directory(&selfplay_dir.join("chunks"))
        .map_err(|error| format!("could not prepare chunk directory: {error}"))?;
    with_shutdown(|finish_tx, finish_rx| async move {
        eprintln!(
            "Starting {} self-play workers; receiving model paths; writing chunks to {}.",
            config.worker_threads * config.workers_per_thread,
            chunks_dir.display(),
        );
        control::run_client_session(config, chunks_dir, finish_tx, finish_rx).await
    })
    .await?;
    eprintln!("Self-play stopped; training chunks drained.");
    Ok(())
}

async fn with_shutdown<F: Future<Output = Result<(), String>>>(
    run: impl FnOnce(watch::Sender<bool>, watch::Receiver<bool>) -> F,
) -> Result<(), String> {
    // Register before starting orchestration. The signal task runs on the
    // runtime worker, independently of synchronous model lifecycle operations.
    let mut signals = ShutdownSignals::new()
        .map_err(|error| format!("could not register shutdown signals: {error}"))?;
    let (finish_tx, finish_rx) = watch::channel(false);
    let signal_finish_tx = finish_tx.clone();
    let mut shutdown_tasks = JoinSet::<()>::new();
    shutdown_tasks.spawn(async move {
        signals.recv().await.unwrap_or_else(|error| {
            fatal(format!("could not receive shutdown signal: {error}"))
        });
        let _ = signal_finish_tx.send(true);
        eprintln!("Finishing active games and draining training chunks; a second shutdown signal forces exit.");
        signals.recv().await.unwrap_or_else(|error| {
            fatal(format!("could not receive shutdown signal: {error}"))
        });
        fatal("second shutdown signal received; exiting immediately");
    });
    // JoinSet aborts the signal task on success or error, keeping the sender
    // alive throughout orchestration without leaving a detached task behind.
    run(finish_tx, finish_rx).await
}

#[cfg(all(test, unix))]
#[path = "../tests/unit/shutdown.rs"]
mod shutdown_tests;
