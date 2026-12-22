// Copyright (C) 2026 Yasvara OS
// SPDX-License-Identifier: Apache-2.0

//! Full Rust `installd` binary entrypoint (SM8735 NEON + HW CRC32C optimized).

fn main() {
    installd_service_rs::daemon::run_daemon();
}
