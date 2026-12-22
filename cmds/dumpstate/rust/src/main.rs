//! Pure Rust rewrite of Android 17 `dumpstate` (`frameworks/native/cmds/dumpstate`).
//! Zero external Rust crates: `std` + raw `extern "C"` libc + `libbinder_ndk` + `libz`.
//! Supports `dumpstate.rc` services (`dumpstate -s`, `dumpstatez -S`, `bugreportd -w`)
//! and full standalone CLI invocation.

mod binder_service;
mod exec;
mod options;
mod sections;
mod socket_control;
mod sys;
mod zip_writer;

use std::env;
use std::process;

use options::{DumpOptions, RunStatus};
use sections::{DumpstateRunner, InitStatus};

fn run_cli(argv: &[String]) -> i32 {
    let mut opts = DumpOptions::default();
    let parse_status = opts.parse_args(argv);

    match parse_status {
        RunStatus::Help => {
            options::show_usage();
            return 0;
        }
        RunStatus::InvalidInput => {
            options::show_usage();
            return 1;
        }
        _ => {}
    }

    if !opts.validate() {
        myloge!("Invalid combination of options: {}", opts.args);
        options::show_usage();
        return 1;
    }

    let is_stream_service = opts.stream_to_socket;
    let is_socket_progress_service = opts.progress_updates_to_socket;
    let header_only = opts.show_header_only;

    let mut runner = DumpstateRunner::new(opts);

    if !header_only {
        match runner.initialize() {
            InitStatus::Ok => {}
            InitStatus::LockOccupied => {
                myloge!("Another bugreport is already in progress. Exiting.");
                return 1;
            }
            InitStatus::Error => {
                myloge!("Failed to initialize dumpstate session.");
                return 1;
            }
        }
    }

    let calling_uid = unsafe { sys::getuid() as i32 };
    let status = runner.run(calling_uid, "");

    // Ensure init oneshot service properties are cleanly stopped when invoked via dumpstate.rc.
    if is_stream_service {
        let _ = sys::set_property("ctl.stop", "dumpstate");
    } else if is_socket_progress_service {
        let _ = sys::set_property("ctl.stop", "dumpstatez");
    }

    match status {
        RunStatus::Ok | RunStatus::Help => 0,
        _ => 1,
    }
}

fn main() {
    let argv: Vec<String> = env::args().collect();

    if options::should_start_service_and_wait(&argv) {
        binder_service::start_and_join();
    } else {
        let code = run_cli(&argv);
        process::exit(code);
    }
}
