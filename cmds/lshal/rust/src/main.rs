// Copyright (C) 2026 The Android Open Source Project
// SPDX-License-Identifier: Apache-2.0

//! Pure Rust rewrite of Android 17 `lshal` (List and debug HIDL HALs).
//! Zero external crates (`std` + raw `extern "C"` libc syscalls only).

mod debug_cmd;
mod hwbinder;
mod list_cmd;
mod proc_inspect;
mod sys;
mod table;
mod vintf_xml;

use std::env;
use std::io::{self, BufWriter, Write};
use std::time::Duration;

use crate::debug_cmd::{debug_usage, run_debug, run_wait, wait_usage};
use crate::hwbinder::HwBinderClient;
use crate::list_cmd::ListCommand;

pub type Status = u32;

pub const OK: Status = 0;
pub const USAGE: Status = 1 << 0;
pub const NO_BINDERIZED_MANAGER: Status = 1 << 1;
#[allow(dead_code)]
pub const NO_PASSTHROUGH_MANAGER: Status = 1 << 2;
pub const DUMP_BINDERIZED_ERROR: Status = 1 << 3;
pub const DUMP_PASSTHROUGH_ERROR: Status = 1 << 4;
#[allow(dead_code)]
pub const DUMP_ALL_LIBS_ERROR: Status = 1 << 5;
pub const IO_ERROR: Status = 1 << 6;
pub const NO_INTERFACE: Status = 1 << 7;
pub const TRANSACTION_ERROR: Status = 1 << 8;
pub const BAD_IMPL: Status = 1 << 9;
pub const VINTF_ERROR: Status = 1 << 10;

const DEFAULT_IPC_CALL_WAIT: Duration = Duration::from_millis(500);

const COMMANDS: &[(&str, &str)] = &[
    ("list", "List HIDL HALs."),
    ("debug", "Debug a specified HIDL HAL."),
    ("help", "Print help message."),
    (
        "wait",
        "Wait for HIDL HAL to start if it is not already started.",
    ),
];

fn help_usage(err: &mut dyn Write) {
    let _ = writeln!(err, "help:");
    let _ = writeln!(err, "    lshal -h");
    let _ = writeln!(err, "    lshal --help");
    let _ = writeln!(err, "    lshal help");
    let _ = writeln!(err, "        Print this help message");
    for &(name, _) in COMMANDS {
        let _ = writeln!(err, "    lshal help {}", name);
        let _ = writeln!(err, "        Print help message for {}", name);
    }
}

fn global_usage(err: &mut dyn Write) {
    let _ = writeln!(err, "lshal: List and debug HIDL HALs.");
    let _ = writeln!(err, "   (for AIDL HALs, see `dumpsys`)\n");
    let _ = writeln!(err, "commands:");

    let name_max_len = COMMANDS.iter().map(|(n, _)| n.len()).max().unwrap_or(0);
    for (idx, &(name, desc)) in COMMANDS.iter().enumerate() {
        if idx != 0 {
            let _ = writeln!(err);
        }
        let _ = write!(err, "    {:<width$}{}", name, desc, width = name_max_len + 8);
    }
    let _ = writeln!(err, "\nIf no command is specified, `list` is the default.\n");

    ListCommand::usage(err);
    let _ = writeln!(err);
    debug_usage(err);
    let _ = writeln!(err);
    help_usage(err);
    let _ = writeln!(err);
    wait_usage(err);
}

fn usage_of_command(cmd: &str, err: &mut dyn Write) -> Status {
    match cmd {
        "list" => ListCommand::usage(err),
        "debug" => debug_usage(err),
        "help" => help_usage(err),
        "wait" => wait_usage(err),
        _ => global_usage(err),
    }
    USAGE
}

fn run_help(args: &[String], err: &mut dyn Write) -> Status {
    if args.is_empty() {
        global_usage(err);
        return OK;
    }
    let _ = usage_of_command(&args[0], err);
    OK
}

fn run_lshal(args: &[String], out: &mut dyn Write, err: &mut dyn Write) -> Status {
    let prog = args.first().map(|s| s.as_str()).unwrap_or("lshal");

    // Determine command and remaining arguments (exact parity with Lshal::parseArgs)
    let (command, cmd_args): (&str, &[String]) = if args.len() <= 1 {
        ("", &[])
    } else {
        let first = args[1].as_str();
        if COMMANDS.iter().any(|&(name, _)| name == first) {
            (first, &args[2..])
        } else if first.starts_with('-') {
            ("", &args[1..])
        } else {
            let _ = writeln!(err, "{}: unrecognized option `{}'", prog, first);
            global_usage(err);
            return USAGE;
        }
    };

    if command == "help" {
        return run_help(cmd_args, err);
    }

    // Lazily open /dev/hwbinder (non-fatal if unavailable; commands report appropriate status).
    let client = HwBinderClient::open().ok();

    let status = match command {
        "" | "list" => {
            let mut list_cmd = ListCommand::new(client.as_ref(), DEFAULT_IPC_CALL_WAIT);
            list_cmd.run(cmd_args, out, err)
        }
        "debug" => run_debug(
            client.as_ref(),
            cmd_args,
            out,
            err,
            DEFAULT_IPC_CALL_WAIT,
        ),
        "wait" => run_wait(client.as_ref(), cmd_args, err, DEFAULT_IPC_CALL_WAIT),
        _ => {
            global_usage(err);
            return USAGE;
        }
    };

    if status == USAGE {
        return usage_of_command(command, err);
    }

    status
}

fn main() {
    sys::install_sigint_handler();

    let args: Vec<String> = env::args().collect();
    let stdout = io::stdout();
    let stderr = io::stderr();
    let mut out = BufWriter::new(stdout.lock());
    let mut err = BufWriter::new(stderr.lock());

    let status = run_lshal(&args, &mut out, &mut err);

    let _ = err.flush();
    let _ = out.flush();
    drop(err);
    drop(out);

    // Match main.cpp: use _exit() to force-terminate any detached timeoutIPC threads.
    sys::exit_immediate(status as i32);
}
