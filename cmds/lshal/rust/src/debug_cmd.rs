// Copyright (C) 2026 The Android Open Source Project
// SPDX-License-Identifier: Apache-2.0

//! `lshal debug` and `lshal wait` subcommands plus `PipeRelay` (workaround for b/111997867).
//! Parity with `DebugCommand.{h,cpp}`, `WaitCommand.{h,cpp}`, `PipeRelay.{h,cpp}`,
//! and `Lshal::emitDebugInfo`.

use std::io::{self, Write};
use std::os::raw::c_int;
use std::thread::{self, JoinHandle};
use std::time::Duration;

use crate::hwbinder::HwBinderClient;
use crate::sys::{self, OwnedFd, POLLHUP, POLLIN};
use crate::vintf_xml::{split_first, FqInstance};
use crate::{Status, IO_ERROR, NO_INTERFACE, OK, TRANSACTION_ERROR, USAGE};

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum ParentDebugInfoLevel {
    Nothing,
    FqnameOnly,
    Full,
}

// ---------------------------------------------------------------------------
// PipeRelay (matches PipeRelay.cpp with trigger pipe for b/111997867)
// ---------------------------------------------------------------------------

struct RelayOutcome {
    data: Vec<u8>,
    errors: Vec<String>,
}

pub struct PipeRelay {
    write_fd: Option<OwnedFd>,
    write_trigger: Option<OwnedFd>,
    thread: Option<JoinHandle<RelayOutcome>>,
}

impl PipeRelay {
    pub fn create(fq_name: String) -> io::Result<Self> {
        let (rfd, wfd) = sys::create_pipe()?;
        let (rfd_trigger, wfd_trigger) = sys::create_pipe()?;

        let handle = thread::spawn(move || {
            let mut data = Vec::new();
            let mut errors = Vec::new();
            let mut buf = [0u8; 1024];

            loop {
                match sys::poll_two(rfd.raw(), POLLIN, rfd_trigger.raw(), 0) {
                    Err(e) => {
                        errors.push(format!("debug {}: poll() failed: {}", fq_name, e));
                        break;
                    }
                    Ok((rev0, rev1)) => {
                        if (rev0 & POLLIN) != 0 {
                            match sys::read_fd_retry(rfd.raw(), &mut buf) {
                                Err(e) => {
                                    errors.push(format!("debug {}: read() failed: {}", fq_name, e));
                                    break;
                                }
                                Ok(0) => {
                                    errors.push(format!(
                                        "Warning: debug {}: poll() indicates POLLIN but no data",
                                        fq_name
                                    ));
                                    continue;
                                }
                                Ok(n) => {
                                    data.extend_from_slice(&buf[..n]);
                                    continue;
                                }
                            }
                        }
                        if (rev0 & POLLHUP) != 0 {
                            break;
                        }
                        if (rev1 & POLLHUP) != 0 && (rev0 & POLLIN) == 0 {
                            break;
                        }
                    }
                }
            }

            RelayOutcome { data, errors }
        });

        Ok(Self {
            write_fd: Some(wfd),
            write_trigger: Some(wfd_trigger),
            thread: Some(handle),
        })
    }

    pub fn fd(&self) -> c_int {
        self.write_fd.as_ref().map(|f| f.raw()).unwrap_or(-1)
    }

    pub fn finish<W: Write + ?Sized>(
        mut self,
        out: &mut W,
        mut err: Option<&mut dyn Write>,
    ) {
        // Close both write ends first so the relay thread observes POLLHUP.
        self.write_fd.take();
        self.write_trigger.take();
        if let Some(handle) = self.thread.take() {
            if let Ok(outcome) = handle.join() {
                if !outcome.data.is_empty() {
                    let _ = out.write_all(&outcome.data);
                }
                if let Some(ref mut e) = err {
                    for msg in outcome.errors {
                        let _ = writeln!(e, "{}", msg);
                    }
                }
            }
        }
    }
}

impl Drop for PipeRelay {
    fn drop(&mut self) {
        self.write_fd.take();
        self.write_trigger.take();
        if let Some(handle) = self.thread.take() {
            let _ = handle.join();
        }
    }
}

// ---------------------------------------------------------------------------
// Shared emit_debug_info helper (matches Lshal::emitDebugInfo)
// ---------------------------------------------------------------------------

pub fn emit_debug_info<W: Write + ?Sized>(
    client: Option<&HwBinderClient>,
    interface_name: &str,
    instance_name: &str,
    options: &[String],
    parent_level: ParentDebugInfoLevel,
    out: &mut W,
    mut err: Option<&mut dyn Write>,
    ipc_timeout: Duration,
) -> Status {
    let Some(client) = client else {
        if let Some(ref mut e) = err {
            let _ = writeln!(
                e,
                "Cannot get {}/{}: /dev/hwbinder unavailable",
                interface_name, instance_name
            );
        }
        return TRANSACTION_ERROR;
    };

    let base_handle = match client.sm_get(interface_name, instance_name, ipc_timeout) {
        Ok(Some(h)) => h,
        Ok(None) => {
            if let Some(ref mut e) = err {
                let _ = writeln!(
                    e,
                    "{}/{} does not exist, or no permission to connect.",
                    interface_name, instance_name
                );
            }
            return NO_INTERFACE;
        }
        Err(e_msg) => {
            if let Some(ref mut e) = err {
                let _ = writeln!(
                    e,
                    "Cannot get {}/{}: {}",
                    interface_name, instance_name, e_msg
                );
            }
            return TRANSACTION_ERROR;
        }
    };

    if parent_level != ParentDebugInfoLevel::Full {
        let descriptor = match client.base_interface_descriptor(base_handle.handle, ipc_timeout) {
            Ok(d) => d,
            Err(_) => {
                if let Some(ref mut e) = err {
                    let _ = writeln!(
                        e,
                        "{}/{} getDescriptor failed",
                        interface_name, instance_name
                    );
                }
                String::new()
            }
        };
        if descriptor != interface_name {
            if parent_level == ParentDebugInfoLevel::FqnameOnly {
                let _ = write!(out, "[See {}/{}]", descriptor, instance_name);
            }
            return OK;
        }
    }

    let fq_full = format!("{}/{}", interface_name, instance_name);
    let relay = match PipeRelay::create(fq_full.clone()) {
        Ok(r) => r,
        Err(io_err) => {
            if let Some(ref mut e) = err {
                let _ = writeln!(e, "Unable to create PipeRelay: {}", io_err);
            }
            return IO_ERROR;
        }
    };

    let call_res = client.base_debug(base_handle.handle, relay.fd(), options);
    match err {
        Some(ref mut e) => relay.finish(out, Some(*e)),
        None => relay.finish(out, None),
    }

    if let Err(e_msg) = call_res {
        if let Some(ref mut e) = err {
            let _ = writeln!(e, "debug() FAILED on {}: {}", fq_full, e_msg);
        }
        return TRANSACTION_ERROR;
    }

    OK
}

// ---------------------------------------------------------------------------
// `lshal debug`
// ---------------------------------------------------------------------------

pub fn debug_usage(err: &mut dyn Write) {
    let _ = write!(
        err,
        "debug:\n\
         \x20   lshal debug [-E] <interface> [options [options [...]]] \n\
         \x20       Print debug information of a specified interface.\n\
         \x20       -E: excludes debug output if HIDL HAL is actually a subclass.\n\
         \x20       <interface>: Format is `android.hardware.foo@1.0::IFoo/default`.\n\
         \x20           If instance name is missing `default` is used.\n\
         \x20       options: space separated options to IBase::debug.\n"
    );
}

pub fn run_debug(
    client: Option<&HwBinderClient>,
    args: &[String],
    out: &mut dyn Write,
    err: &mut dyn Write,
    ipc_timeout: Duration,
) -> Status {
    if args.is_empty() {
        return USAGE;
    }
    let mut idx = 0usize;
    let mut parent_level = ParentDebugInfoLevel::Full;
    if args[idx] == "-E" {
        parent_level = ParentDebugInfoLevel::Nothing;
        idx += 1;
    }
    if idx >= args.len() {
        return USAGE;
    }

    let raw_iface = &args[idx];
    let options: Vec<String> = args[idx + 1..].to_vec();

    let (iface, inst) = split_first(raw_iface, '/');
    if !FqInstance::is_valid_fq_interface(iface) {
        let _ = writeln!(err, "Invalid fully-qualified name '{}'\n", iface);
        return USAGE;
    }
    let instance = if inst.is_empty() { "default" } else { inst };

    emit_debug_info(
        client,
        iface,
        instance,
        &options,
        parent_level,
        &mut *out,
        Some(err),
        ipc_timeout,
    )
}

// ---------------------------------------------------------------------------
// `lshal wait`
// ---------------------------------------------------------------------------

pub fn wait_usage(err: &mut dyn Write) {
    let _ = write!(
        err,
        "wait:\n\
         \x20   lshal wait <interface/instance> \n\
         \x20       For a HAL that is on the device, wait for the HAL to start.\n\
         \x20       This will not start a HAL unless it is configured as a lazy HAL.\n\
         \x20       <interface>: Format is `android.hardware.foo@1.0::IFoo/default`.\n\
         \x20           If instance name is missing `default` is used.\n"
    );
}

pub fn run_wait(
    client: Option<&HwBinderClient>,
    args: &[String],
    err: &mut dyn Write,
    ipc_timeout: Duration,
) -> Status {
    if args.len() != 1 {
        return USAGE;
    }
    let (iface, inst) = split_first(&args[0], '/');
    let instance = if inst.is_empty() { "default" } else { inst };

    if !FqInstance::is_valid_fq_interface(iface) {
        let _ = writeln!(err, "Invalid fully-qualified name '{}'\n", iface);
        return USAGE;
    }

    let Some(client) = client else {
        let _ = writeln!(
            err,
            "Service not found (missing permissions or not in VINTF manifest?)."
        );
        return NO_INTERFACE;
    };

    // Poll hwservicemanager until the HAL registers (or SIGINT terminates the process).
    loop {
        match client.sm_get(iface, instance, ipc_timeout) {
            Ok(Some(_handle)) => return OK,
            Ok(None) => {
                thread::sleep(Duration::from_millis(100));
            }
            Err(_) => {
                let _ = writeln!(
                    err,
                    "Service not found (missing permissions or not in VINTF manifest?)."
                );
                return NO_INTERFACE;
            }
        }
    }
}
