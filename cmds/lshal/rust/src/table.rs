// Copyright (C) 2026 The Android Open Source Project
// SPDX-License-Identifier: Apache-2.0

//! Tabular data model and aligned text table formatter.
//! Parity with AOSP `TableEntry.{h,cpp}` and `TextTable.{h,cpp}`.

use std::fmt;
use std::io::{self, Write};

pub const NO_PID: i32 = -1;
pub const NO_PTR: u64 = 0;

pub const EMPTY_HASH_HEX: &str =
    "0000000000000000000000000000000000000000000000000000000000000000";

pub const VINTF_INFO_EMPTY: u32 = 0;
pub const DEVICE_MANIFEST: u32 = 1 << 0;
pub const DEVICE_MATRIX: u32 = 1 << 1;
pub const FRAMEWORK_MANIFEST: u32 = 1 << 2;
pub const FRAMEWORK_MATRIX: u32 = 1 << 3;

#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Transport {
    Empty,
    Hwbinder,
    Passthrough,
}

impl Default for Transport {
    fn default() -> Self {
        Self::Empty
    }
}

impl fmt::Display for Transport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Transport::Empty => f.write_str(""),
            Transport::Hwbinder => f.write_str("hwbinder"),
            Transport::Passthrough => f.write_str("passthrough"),
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum Arch {
    Empty,
    Arch32,
    Arch64,
    Arch32_64,
}

impl Default for Arch {
    fn default() -> Self {
        Self::Empty
    }
}

impl Arch {
    pub fn from_debug_arch(v: i32) -> Self {
        match v {
            1 => Arch::Arch64,
            2 => Arch::Arch32,
            _ => Arch::Empty,
        }
    }

    pub fn merge(self, other: Arch) -> Arch {
        match (self, other) {
            (Arch::Empty, x) | (x, Arch::Empty) => x,
            (Arch::Arch32, Arch::Arch32) => Arch::Arch32,
            (Arch::Arch64, Arch::Arch64) => Arch::Arch64,
            _ => Arch::Arch32_64,
        }
    }

    pub fn contains(self, sub: Arch) -> bool {
        match (self, sub) {
            (_, Arch::Empty) => true,
            (Arch::Arch32_64, _) => true,
            (a, b) => a == b,
        }
    }

    pub fn as_table_str(self) -> &'static str {
        match self {
            Arch::Arch64 => "64",
            Arch::Arch32 => "32",
            Arch::Arch32_64 => "32+64",
            Arch::Empty => "?",
        }
    }

    pub fn as_xml_attr(self) -> Option<&'static str> {
        match self {
            Arch::Arch64 => Some("64"),
            Arch::Arch32 => Some("32"),
            Arch::Arch32_64 => Some("32+64"),
            Arch::Empty => None,
        }
    }

    pub fn from_xml_attr(s: &str) -> Self {
        match s.trim() {
            "64" => Arch::Arch64,
            "32" => Arch::Arch32,
            "32+64" => Arch::Arch32_64,
            _ => Arch::Empty,
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum Partition {
    Unknown,
    System,
    Vendor,
    Odm,
}

impl Default for Partition {
    fn default() -> Self {
        Self::Unknown
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum ServiceStatus {
    Unknown,
    Alive,
    NonResponsive,
    Declared,
}

impl Default for ServiceStatus {
    fn default() -> Self {
        Self::Unknown
    }
}

impl ServiceStatus {
    pub fn as_str(self) -> &'static str {
        match self {
            ServiceStatus::Alive => "alive",
            ServiceStatus::NonResponsive => "non-responsive",
            ServiceStatus::Declared => "declared",
            ServiceStatus::Unknown => "N/A",
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum TableColumnType {
    InterfaceName,
    Transport,
    ServerPid,
    ServerAddr,
    Arch,
    Threads,
    Released,
    Hash,
    Vintf,
    ServiceStatus,
    ClientPids,
    ServerCmd,
    ClientCmds,
}

impl TableColumnType {
    pub fn all_standard() -> &'static [TableColumnType] {
        &[
            TableColumnType::InterfaceName,
            TableColumnType::Transport,
            TableColumnType::ServerPid,
            TableColumnType::ServerAddr,
            TableColumnType::Arch,
            TableColumnType::Threads,
            TableColumnType::Released,
            TableColumnType::Hash,
            TableColumnType::Vintf,
            TableColumnType::ServiceStatus,
            TableColumnType::ClientPids,
        ]
    }

    pub fn title(self) -> &'static str {
        match self {
            TableColumnType::InterfaceName => "Interface",
            TableColumnType::Transport => "Transport",
            TableColumnType::ServerPid => "Server",
            TableColumnType::ServerCmd => "Server CMD",
            TableColumnType::ServerAddr => "PTR",
            TableColumnType::ClientPids => "Clients",
            TableColumnType::ClientCmds => "Clients CMD",
            TableColumnType::Arch => "Arch",
            TableColumnType::Threads => "Thread Use",
            TableColumnType::Released => "R",
            TableColumnType::Hash => "Hash",
            TableColumnType::Vintf => "VINTF",
            TableColumnType::ServiceStatus => "Status",
        }
    }
}

#[derive(Clone, Debug)]
pub struct TableEntry {
    pub interface_name: String,
    pub transport: Transport,
    pub server_pid: i32,
    pub thread_usage: u32,
    pub thread_count: u32,
    pub server_cmdline: String,
    pub server_object_address: u64,
    pub client_pids: Vec<i32>,
    pub client_cmdlines: Vec<String>,
    pub arch: Arch,
    pub hash: String,
    pub partition: Partition,
    pub vintf_info: u32,
    pub service_status: ServiceStatus,
}

impl Default for TableEntry {
    fn default() -> Self {
        Self {
            interface_name: String::new(),
            transport: Transport::Empty,
            server_pid: NO_PID,
            thread_usage: 0,
            thread_count: 0,
            server_cmdline: String::new(),
            server_object_address: NO_PTR,
            client_pids: Vec::new(),
            client_cmdlines: Vec::new(),
            arch: Arch::Empty,
            hash: String::new(),
            partition: Partition::Unknown,
            vintf_info: VINTF_INFO_EMPTY,
            service_status: ServiceStatus::Unknown,
        }
    }
}

impl TableEntry {
    pub fn get_thread_usage(&self) -> String {
        if self.thread_count == 0 {
            "N/A".to_string()
        } else {
            format!("{}/{}", self.thread_usage, self.thread_count)
        }
    }

    pub fn is_released(&self) -> &'static str {
        if self.hash.is_empty() {
            "?"
        } else if self.hash == EMPTY_HASH_HEX {
            "N"
        } else {
            "Y"
        }
    }

    pub fn get_vintf_info(&self) -> String {
        let mut parts = Vec::with_capacity(4);
        if (self.vintf_info & DEVICE_MANIFEST) != 0 {
            parts.push("DM");
        }
        if (self.vintf_info & DEVICE_MATRIX) != 0 {
            parts.push("DC");
        }
        if (self.vintf_info & FRAMEWORK_MANIFEST) != 0 {
            parts.push("FM");
        }
        if (self.vintf_info & FRAMEWORK_MATRIX) != 0 {
            parts.push("FC");
        }
        if parts.is_empty() {
            "X".to_string()
        } else {
            parts.join(",")
        }
    }

    pub fn get_field(&self, col: TableColumnType) -> String {
        match col {
            TableColumnType::InterfaceName => self.interface_name.clone(),
            TableColumnType::Transport => self.transport.to_string(),
            TableColumnType::ServerPid => {
                if self.server_pid == NO_PID {
                    "N/A".to_string()
                } else {
                    self.server_pid.to_string()
                }
            }
            TableColumnType::ServerCmd => self.server_cmdline.clone(),
            TableColumnType::ServerAddr => {
                if self.server_object_address == NO_PTR {
                    "N/A".to_string()
                } else {
                    format!("{:016x}", self.server_object_address)
                }
            }
            TableColumnType::ClientPids => self
                .client_pids
                .iter()
                .map(|p| p.to_string())
                .collect::<Vec<_>>()
                .join(" "),
            TableColumnType::ClientCmds => self.client_cmdlines.join(";"),
            TableColumnType::Arch => self.arch.as_table_str().to_string(),
            TableColumnType::Threads => self.get_thread_usage(),
            TableColumnType::Released => self.is_released().to_string(),
            TableColumnType::Hash => self.hash.clone(),
            TableColumnType::Vintf => self.get_vintf_info(),
            TableColumnType::ServiceStatus => self.service_status.as_str().to_string(),
        }
    }
}

#[derive(Default)]
pub struct Table {
    pub description: String,
    pub entries: Vec<TableEntry>,
    pub selected_columns: Vec<TableColumnType>,
}

impl Table {
    pub fn add(&mut self, entry: TableEntry) {
        self.entries.push(entry);
    }

    pub fn create_text_table<F>(&self, neat: bool, mut emit_debug_info: Option<F>) -> TextTable
    where
        F: FnMut(&str) -> String,
    {
        let mut tt = TextTable::default();
        if !neat {
            tt.add_line(self.description.clone());
            let header: Vec<String> = self
                .selected_columns
                .iter()
                .map(|c| c.title().to_string())
                .collect();
            tt.add_row(header);
        }

        for entry in &self.entries {
            let row: Vec<String> = self
                .selected_columns
                .iter()
                .map(|&c| entry.get_field(c))
                .collect();
            tt.add_row(row);

            if let Some(ref mut cb) = emit_debug_info {
                let dbg = cb(&entry.interface_name);
                if !dbg.is_empty() {
                    tt.add_line(dbg);
                }
            }
        }
        tt
    }
}

pub enum TextTableRow {
    Line(String),
    Row(Vec<String>),
}

#[derive(Default)]
pub struct TextTable {
    widths: Vec<usize>,
    rows: Vec<TextTableRow>,
}

impl TextTable {
    fn compute_width(&mut self, fields: &[String]) {
        if self.widths.len() < fields.len() {
            self.widths.resize(fields.len(), 0);
        }
        for (i, f) in fields.iter().enumerate() {
            if f.len() > self.widths[i] {
                self.widths[i] = f.len();
            }
        }
    }

    pub fn add_row(&mut self, fields: Vec<String>) {
        self.compute_width(&fields);
        self.rows.push(TextTableRow::Row(fields));
    }

    pub fn add_line(&mut self, line: String) {
        self.rows.push(TextTableRow::Line(line));
    }

    pub fn add_all(&mut self, other: TextTable) {
        for row in other.rows {
            if let TextTableRow::Row(ref fields) = row {
                self.compute_width(fields);
            }
            self.rows.push(row);
        }
    }

    pub fn dump<W: Write + ?Sized>(&self, out: &mut W) -> io::Result<()> {
        for row in &self.rows {
            match row {
                TextTableRow::Line(s) => {
                    writeln!(out, "{}", s)?;
                }
                TextTableRow::Row(fields) => {
                    let last = fields.len().saturating_sub(1);
                    for (i, f) in fields.iter().enumerate() {
                        if i != 0 {
                            out.write_all(b" ")?;
                        }
                        if i < last {
                            let w = self.widths[i];
                            write!(out, "{:<width$}", f, width = w)?;
                        } else {
                            out.write_all(f.as_bytes())?;
                        }
                    }
                    out.write_all(b"\n")?;
                }
            }
        }
        Ok(())
    }
}

pub fn hex_encode_lower(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}
