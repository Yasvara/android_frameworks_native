// Copyright (C) 2026 The Android Open Source Project
// SPDX-License-Identifier: Apache-2.0

//! `lshal list` subcommand — full CLI option parsing, HIDL/passthrough/VINTF/lazy fetching,
//! postprocessing, tabular rendering, and `--init-vintf` skeleton manifest output.
//! Parity with `ListCommand.{h,cpp}`.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io::{BufWriter, Write};
use std::time::Duration;

use crate::debug_cmd::{emit_debug_info, ParentDebugInfoLevel};
use crate::hwbinder::{enumerate_passthrough_libraries, HwBinderClient};
use crate::proc_inspect::{
    get_cmdline, get_hwbinder_pid_info, get_partition, parse_partition, BinderPidInfo,
};
use crate::sys;
use crate::table::{
    hex_encode_lower, Arch, Partition, ServiceStatus, Table, TableColumnType, TableEntry,
    TextTable, Transport, NO_PID, NO_PTR, VINTF_INFO_EMPTY,
};
use crate::vintf_xml::{
    get_package_and_version, split_first, FqInstance, SkeletonManifest, Version, VintfDatabase,
    INIT_VINTF_NOTES,
};
use crate::{
    Status, BAD_IMPL, DUMP_BINDERIZED_ERROR, DUMP_PASSTHROUGH_ERROR, IO_ERROR,
    NO_BINDERIZED_MANAGER, NO_INTERFACE, OK, TRANSACTION_ERROR, USAGE, VINTF_ERROR,
};

#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum HalType {
    BinderizedServices,
    PassthroughClients,
    PassthroughLibraries,
    VintfManifest,
    LazyHals,
}

impl HalType {
    fn all() -> &'static [HalType] {
        &[
            HalType::BinderizedServices,
            HalType::PassthroughClients,
            HalType::PassthroughLibraries,
            HalType::VintfManifest,
            HalType::LazyHals,
        ]
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum SortBy {
    None,
    Interface,
    Pid,
}

pub struct ListCommand<'a> {
    client: Option<&'a HwBinderClient>,
    ipc_timeout: Duration,

    services_table: Table,
    passthrough_ref_table: Table,
    implementations_table: Table,
    manifest_hals_table: Table,
    lazy_hals_table: Table,

    file_output_path: Option<String>,
    sort_by: SortBy,
    emit_debug_info: bool,
    vintf: bool,
    vintf_partition: Partition,
    neat: bool,
    enable_cmdlines: bool,

    list_types: Vec<HalType>,
    fetch_types: BTreeSet<HalType>,
    selected_columns: Vec<TableColumnType>,

    cmdlines: BTreeMap<i32, String>,
    cached_pid_infos: BTreeMap<i32, Option<BinderPidInfo>>,
    partitions: BTreeMap<i32, Partition>,
    vintf_db: Option<VintfDatabase>,
}

impl<'a> ListCommand<'a> {
    pub fn new(client: Option<&'a HwBinderClient>, ipc_timeout: Duration) -> Self {
        Self {
            client,
            ipc_timeout,
            services_table: Table::default(),
            passthrough_ref_table: Table::default(),
            implementations_table: Table::default(),
            manifest_hals_table: Table::default(),
            lazy_hals_table: Table::default(),
            file_output_path: None,
            sort_by: SortBy::None,
            emit_debug_info: false,
            vintf: false,
            vintf_partition: Partition::Unknown,
            neat: false,
            enable_cmdlines: false,
            list_types: Vec::new(),
            fetch_types: BTreeSet::new(),
            selected_columns: Vec::new(),
            cmdlines: BTreeMap::new(),
            cached_pid_infos: BTreeMap::new(),
            partitions: BTreeMap::new(),
            vintf_db: None,
        }
    }

    pub fn usage(err: &mut dyn Write) {
        let _ = write!(
            err,
            "list:\n\
             \x20   lshal\n\
             \x20   lshal list\n\
             \x20       List all hals with default ordering and columns (`lshal list -Vliepc`)\n\
             \x20   lshal list [-h|--help]\n\
             \x20       -h, --help: Print help message for list (`lshal help list`)\n\
             \x20   lshal [list] [OPTIONS...]\n\
             \x20       -i, --interface: print the instance name column\n\
             \x20       -l, --released: print the 'is released?' column\n\
             \x20           (Y=released, N=unreleased, ?=unknown)\n\
             \x20       -t, --transport: print the transport mode column\n\
             \x20       -r, --arch: print the bitness column\n\
             \x20       -s, --hash: print hash of the interface\n\
             \x20       -p, --pid: print the server PID, or server cmdline if -m is set\n\
             \x20       -a, --address: print the server object address column\n\
             \x20       -c, --clients: print the client PIDs, or client cmdlines if -m is set\n\
             \x20       -e, --threads: print currently used/available threads\n\
             \x20           (note, available threads created lazily)\n\
             \x20       -m, --cmdline: print cmdline instead of PIDs\n\
             \x20       -d[=<arg>], --debug[=<arg>]: Emit debug info from\n\
             \x20           IBase::debug with empty options. Cannot be used with --neat.\n\
             \x20           Writes to specified file if 'arg' is provided, otherwise stdout.\n\
             \x20       -o=<arg>, --output=<arg>: write output to specified file\n\
             \x20       -V, --vintf: print VINTF info. This column contains a comma-separated list of:\n\
             \x20               - DM: if the HIDL HAL is in the device manifest\n\
             \x20               - DC: if the HIDL HAL is in the device compatibility matrix\n\
             \x20               - FM: if the HIDL HAL is in the framework manifest\n\
             \x20               - FC: if the HIDL HAL is in the framework compatibility matrix\n\
             \x20               - X: if the HIDL HAL is in none of the above lists\n\
             \x20       -S, --service-status: print service status column. Possible values are:\n\
             \x20               - alive: alive and running hwbinder service;\n\
             \x20               - non-responsive: registered to hwservicemanager but is not responsive;\n\
             \x20               - declared: only declared in VINTF manifest but is not registered to hwservicemanager;\n\
             \x20               - N/A: no information for passthrough HALs.\n\
             \x20       -A, --all: print all columns\n\
             \x20       --init-vintf[=<arg>]: form a skeleton HAL manifest to specified file,\n\
             \x20           or stdout if no file specified.\n\
             \x20       --init-vintf-partition=<arg>: Specify the partition of the HAL manifest\n\
             \x20           generated by --init-vintf.\n\
             \x20           Valid values are 'system', 'vendor', and 'odm'. Default is 'vendor'.\n\
             \x20       --sort=<arg>: sort by a column. 'arg' can be (i|interface) or (p|pid).\n\
             \x20       --neat: output is machine parsable (no explanatory text).\n\
             \x20           Cannot be used with --debug.\n\
             \x20       --types=<arg>: comma-separated list of one or more sections.\n\
             \x20           The output is restricted to the selected section(s). Valid options\n\
             \x20           are: (b|binderized), (c|passthrough_clients), (l|passthrough_libs), (v|vintf), (z|lazy), and (a|all).\n\
             \x20           Default is `b,c,l`.\n"
        );
    }

    pub fn run(&mut self, args: &[String], out: &mut dyn Write, err: &mut dyn Write) -> Status {
        let status = self.parse_args(args, err);
        if status != OK {
            return status;
        }
        let mut status = self.fetch(err);
        self.postprocess(err);
        status |= self.dump(out, err);
        status
    }

    fn parse_args(&mut self, args: &[String], err: &mut dyn Write) -> Status {
        self.list_types.clear();
        let mut i = 0usize;

        while i < args.len() {
            let arg = &args[i];
            if arg == "--" {
                i += 1;
                if i < args.len() {
                    let _ = writeln!(err, "unrecognized option `{}'", args[i]);
                    return USAGE;
                }
                break;
            }
            if let Some(long_part) = arg.strip_prefix("--") {
                let (name, inline_val) = match long_part.split_once('=') {
                    Some((k, v)) => (k, Some(v)),
                    None => (long_part, None),
                };
                match name {
                    "help" => return USAGE,
                    "interface" => self.selected_columns.push(TableColumnType::InterfaceName),
                    "released" => self.selected_columns.push(TableColumnType::Released),
                    "transport" => self.selected_columns.push(TableColumnType::Transport),
                    "arch" => self.selected_columns.push(TableColumnType::Arch),
                    "hash" => self.selected_columns.push(TableColumnType::Hash),
                    "pid" => self.selected_columns.push(TableColumnType::ServerPid),
                    "address" => self.selected_columns.push(TableColumnType::ServerAddr),
                    "clients" => self.selected_columns.push(TableColumnType::ClientPids),
                    "threads" => self.selected_columns.push(TableColumnType::Threads),
                    "cmdline" => self.enable_cmdlines = true,
                    "vintf" => self.selected_columns.push(TableColumnType::Vintf),
                    "service-status" => self.selected_columns.push(TableColumnType::ServiceStatus),
                    "all" => self
                        .selected_columns
                        .extend_from_slice(TableColumnType::all_standard()),
                    "neat" => self.neat = true,
                    "debug" => {
                        self.emit_debug_info = true;
                        if let Some(v) = inline_val {
                            self.file_output_path = Some(v.to_string());
                        }
                    }
                    "output" => {
                        let val = match inline_val {
                            Some(v) => v,
                            None => {
                                i += 1;
                                if i >= args.len() {
                                    let _ = writeln!(err, "unrecognized option `{}'", arg);
                                    return USAGE;
                                }
                                &args[i]
                            }
                        };
                        self.file_output_path = Some(val.to_string());
                    }
                    "init-vintf" => {
                        self.vintf = true;
                        if self.vintf_partition == Partition::Unknown {
                            self.vintf_partition = Partition::Vendor;
                        }
                        if let Some(v) = inline_val {
                            self.file_output_path = Some(v.to_string());
                        }
                    }
                    "init-vintf-partition" => {
                        let val = match inline_val {
                            Some(v) => v,
                            None => {
                                i += 1;
                                if i >= args.len() {
                                    return USAGE;
                                }
                                &args[i]
                            }
                        };
                        let p = parse_partition(val);
                        if p == Partition::Unknown {
                            return USAGE;
                        }
                        self.vintf_partition = p;
                    }
                    "sort" => {
                        let val = match inline_val {
                            Some(v) => v,
                            None => {
                                i += 1;
                                if i >= args.len() {
                                    return USAGE;
                                }
                                &args[i]
                            }
                        };
                        match val {
                            "interface" | "i" => self.sort_by = SortBy::Interface,
                            "pid" | "p" => self.sort_by = SortBy::Pid,
                            _ => {
                                let _ = writeln!(err, "Unrecognized sorting column: {}", val);
                                return USAGE;
                            }
                        }
                    }
                    "types" => {
                        let val = match inline_val {
                            Some(v) => v,
                            None => {
                                i += 1;
                                if i >= args.len() {
                                    return USAGE;
                                }
                                &args[i]
                            }
                        };
                        if self.parse_types_arg(val, err) != OK {
                            return USAGE;
                        }
                    }
                    _ => {
                        let _ = writeln!(err, "unrecognized option `{}'", arg);
                        return USAGE;
                    }
                }
                i += 1;
                continue;
            }

            if let Some(short_cluster) = arg.strip_prefix('-') {
                if short_cluster.is_empty() {
                    let _ = writeln!(err, "unrecognized option `{}'", arg);
                    return USAGE;
                }
                let chars: Vec<char> = short_cluster.chars().collect();
                let mut j = 0usize;
                while j < chars.len() {
                    let ch = chars[j];
                    match ch {
                        'h' => return USAGE,
                        'i' => self.selected_columns.push(TableColumnType::InterfaceName),
                        'l' => self.selected_columns.push(TableColumnType::Released),
                        't' => self.selected_columns.push(TableColumnType::Transport),
                        'r' => self.selected_columns.push(TableColumnType::Arch),
                        's' => self.selected_columns.push(TableColumnType::Hash),
                        'p' => self.selected_columns.push(TableColumnType::ServerPid),
                        'a' => self.selected_columns.push(TableColumnType::ServerAddr),
                        'c' => self.selected_columns.push(TableColumnType::ClientPids),
                        'e' => self.selected_columns.push(TableColumnType::Threads),
                        'm' => self.enable_cmdlines = true,
                        'V' => self.selected_columns.push(TableColumnType::Vintf),
                        'S' => self.selected_columns.push(TableColumnType::ServiceStatus),
                        'A' => self
                            .selected_columns
                            .extend_from_slice(TableColumnType::all_standard()),
                        'd' => {
                            self.emit_debug_info = true;
                            if j + 1 < chars.len() {
                                let rest: String = chars[j + 1..].iter().collect();
                                let path = rest.strip_prefix('=').unwrap_or(&rest);
                                self.file_output_path = Some(path.to_string());
                                break;
                            }
                        }
                        'o' => {
                            if j + 1 < chars.len() {
                                let rest: String = chars[j + 1..].iter().collect();
                                let path = rest.strip_prefix('=').unwrap_or(&rest);
                                self.file_output_path = Some(path.to_string());
                                break;
                            } else {
                                i += 1;
                                if i >= args.len() {
                                    let _ = writeln!(err, "unrecognized option `{}'", arg);
                                    return USAGE;
                                }
                                self.file_output_path = Some(args[i].clone());
                                break;
                            }
                        }
                        _ => {
                            let _ = writeln!(err, "unrecognized option `{}'", arg);
                            return USAGE;
                        }
                    }
                    j += 1;
                }
                i += 1;
                continue;
            }

            let _ = writeln!(err, "unrecognized option `{}'", arg);
            return USAGE;
        }

        if self.neat && self.emit_debug_info {
            let _ = writeln!(err, "Error: --neat should not be used with --debug.");
            return USAGE;
        }

        if self.selected_columns.is_empty() {
            self.selected_columns = vec![
                TableColumnType::Vintf,
                TableColumnType::Released,
                TableColumnType::InterfaceName,
                TableColumnType::Threads,
                TableColumnType::ServerPid,
                TableColumnType::ClientPids,
            ];
        }

        if self.enable_cmdlines {
            for col in &mut self.selected_columns {
                if *col == TableColumnType::ServerPid {
                    *col = TableColumnType::ServerCmd;
                } else if *col == TableColumnType::ClientPids {
                    *col = TableColumnType::ClientCmds;
                }
            }
        }

        if self.list_types.is_empty() {
            self.list_types = vec![
                HalType::BinderizedServices,
                HalType::PassthroughClients,
                HalType::PassthroughLibraries,
            ];
        }
        self.init_fetch_types();

        let cols = self.selected_columns.clone();
        for ty in self.list_types.clone() {
            self.table_mut(ty).selected_columns = cols.clone();
        }

        OK
    }

    fn parse_types_arg(&mut self, arg: &str, err: &mut dyn Write) -> Status {
        for part in arg.split(',') {
            if part.is_empty() {
                continue;
            }
            let mapped: &[HalType] = match part {
                "binderized" | "b" => &[HalType::BinderizedServices],
                "passthrough_clients" | "c" => &[HalType::PassthroughClients],
                "passthrough_libs" | "l" => &[HalType::PassthroughLibraries],
                "vintf" | "v" => &[HalType::VintfManifest],
                "lazy" | "z" => &[HalType::LazyHals],
                "all" | "a" => HalType::all(),
                _ => {
                    let _ = writeln!(err, "Unrecognized HAL type: {}", part);
                    return USAGE;
                }
            };
            for &ht in mapped {
                if !self.list_types.contains(&ht) {
                    self.list_types.push(ht);
                }
            }
        }
        if self.list_types.is_empty() {
            USAGE
        } else {
            OK
        }
    }

    fn init_fetch_types(&mut self) {
        self.fetch_types.clear();
        for &ty in &self.list_types {
            self.fetch_types.insert(ty);
            if ty == HalType::LazyHals {
                self.fetch_types.insert(HalType::BinderizedServices);
                self.fetch_types.insert(HalType::PassthroughLibraries);
                self.fetch_types.insert(HalType::VintfManifest);
            }
        }
    }

    fn should_fetch(&self, ty: HalType) -> bool {
        self.fetch_types.contains(&ty)
    }

    fn table_ref(&self, ty: HalType) -> &Table {
        match ty {
            HalType::BinderizedServices => &self.services_table,
            HalType::PassthroughClients => &self.passthrough_ref_table,
            HalType::PassthroughLibraries => &self.implementations_table,
            HalType::VintfManifest => &self.manifest_hals_table,
            HalType::LazyHals => &self.lazy_hals_table,
        }
    }

    fn table_mut(&mut self, ty: HalType) -> &mut Table {
        match ty {
            HalType::BinderizedServices => &mut self.services_table,
            HalType::PassthroughClients => &mut self.passthrough_ref_table,
            HalType::PassthroughLibraries => &mut self.implementations_table,
            HalType::VintfManifest => &mut self.manifest_hals_table,
            HalType::LazyHals => &mut self.lazy_hals_table,
        }
    }

    fn ensure_vintf_db(&mut self) -> &VintfDatabase {
        if self.vintf_db.is_none() {
            self.vintf_db = Some(VintfDatabase::load_from_system());
        }
        self.vintf_db.as_ref().unwrap()
    }

    fn get_cmdline_cached(&mut self, pid: i32) -> String {
        if pid == NO_PID {
            return String::new();
        }
        if let Some(s) = self.cmdlines.get(&pid) {
            return s.clone();
        }
        let cmd = get_cmdline(pid);
        self.cmdlines.insert(pid, cmd.clone());
        cmd
    }

    fn remove_dead_processes(&mut self, pids: &mut Vec<i32>) {
        let my_pid = sys::current_pid();
        let mut alive = Vec::with_capacity(pids.len());
        for &pid in pids.iter() {
            if pid == my_pid {
                continue;
            }
            if !self.get_cmdline_cached(pid).is_empty() {
                alive.push(pid);
            }
        }
        *pids = alive;
    }

    fn get_partition_cached(&mut self, pid: i32) -> Partition {
        if pid == NO_PID {
            return Partition::Unknown;
        }
        if let Some(&p) = self.partitions.get(&pid) {
            return p;
        }
        let p = get_partition(pid);
        self.partitions.insert(pid, p);
        p
    }

    fn get_pid_info_cached(&mut self, server_pid: i32) -> Option<&BinderPidInfo> {
        if !self.cached_pid_infos.contains_key(&server_pid) {
            let info = get_hwbinder_pid_info(server_pid);
            self.cached_pid_infos.insert(server_pid, info);
        }
        self.cached_pid_infos.get(&server_pid).and_then(|o| o.as_ref())
    }

    // -----------------------------------------------------------------------
    // Fetch phase
    // -----------------------------------------------------------------------

    fn fetch(&mut self, err: &mut dyn Write) -> Status {
        let mut status = OK;
        if self.client.is_none() {
            let _ = writeln!(err, "Failed to get defaultServiceManager()!");
            status |= NO_BINDERIZED_MANAGER;
        } else {
            status |= self.fetch_binderized(err);
            status |= self.fetch_passthrough(err);
        }
        status |= self.fetch_all_libraries();
        status |= self.fetch_manifest_hals();
        status |= self.fetch_lazy_hals(err);
        status
    }

    fn fetch_binderized(&mut self, err: &mut dyn Write) -> Status {
        if !self.should_fetch(HalType::BinderizedServices) {
            return OK;
        }
        let Some(client) = self.client else {
            return NO_BINDERIZED_MANAGER;
        };

        let fq_names = match client.sm_list(self.ipc_timeout) {
            Ok(v) => v,
            Err(e) => {
                let _ = writeln!(err, "Error: Failed to list services for hwbinder: {}", e);
                return DUMP_BINDERIZED_ERROR;
            }
        };

        let mut status = OK;
        let mut all_entries: BTreeMap<String, TableEntry> = BTreeMap::new();

        for fq_name in fq_names {
            let mut entry = TableEntry {
                interface_name: fq_name.clone(),
                transport: Transport::Hwbinder,
                service_status: ServiceStatus::NonResponsive,
                ..Default::default()
            };
            status |= self.fetch_binderized_entry(client, &mut entry, err);
            all_entries.insert(fq_name, entry);
        }

        for (_, entry) in all_entries {
            self.services_table.add(entry);
        }
        status
    }

    fn fetch_binderized_entry(
        &mut self,
        client: &HwBinderClient,
        entry: &mut TableEntry,
        err: &mut dyn Write,
    ) -> Status {
        let mut status = OK;
        let (service_name, instance_name) = split_first(&entry.interface_name, '/');
        let service_name = service_name.to_string();
        let instance_name = instance_name.to_string();

        let service = match client.sm_get(&service_name, &instance_name, self.ipc_timeout) {
            Ok(Some(h)) => h,
            Ok(None) => {
                let _ = writeln!(
                    err,
                    "Warning: Skipping \"{}\": cannot be fetched from service manager (null)",
                    entry.interface_name
                );
                return DUMP_BINDERIZED_ERROR | NO_INTERFACE;
            }
            Err(e) => {
                let _ = writeln!(
                    err,
                    "Warning: Skipping \"{}\": cannot be fetched from service manager:{}",
                    entry.interface_name, e
                );
                return DUMP_BINDERIZED_ERROR | TRANSACTION_ERROR;
            }
        };

        // getDebugInfo
        match client.base_get_debug_info(service.handle, self.ipc_timeout) {
            Ok(dbg) => {
                entry.server_pid = dbg.pid;
                entry.server_object_address = dbg.ptr;
                entry.arch = dbg.arch;

                if dbg.pid != NO_PID {
                    if let Some(pid_info) = self.get_pid_info_cached(dbg.pid).cloned() {
                        if dbg.ptr != NO_PTR {
                            if let Some(clients) = pid_info.ref_pids.get(&dbg.ptr) {
                                entry.client_pids = clients.clone();
                            }
                        }
                        entry.thread_usage = pid_info.thread_usage;
                        entry.thread_count = pid_info.thread_count;
                    } else {
                        let _ = writeln!(
                            err,
                            "Warning: Skipping \"{}\": no information for PID {}, are you root?",
                            entry.interface_name, dbg.pid
                        );
                        status |= DUMP_BINDERIZED_ERROR | IO_ERROR;
                    }
                }
            }
            Err(e) => {
                let _ = writeln!(
                    err,
                    "Warning: Skipping \"{}\": debugging information cannot be retrieved: {}",
                    entry.interface_name, e
                );
                status |= DUMP_BINDERIZED_ERROR | TRANSACTION_ERROR;
            }
        }

        // interfaceChain + getHashChain
        match client.base_interface_chain(service.handle, self.ipc_timeout) {
            Ok(chain) => {
                if let Some(hash_idx) = chain.iter().position(|c| c == &service_name) {
                    match client.base_get_hash_chain(service.handle, self.ipc_timeout) {
                        Ok(hashes) => {
                            if hash_idx < hashes.len() {
                                entry.hash = hex_encode_lower(&hashes[hash_idx]);
                            } else {
                                let _ = writeln!(
                                    err,
                                    "Warning: Skipping \"{}\": interfaceChain indicates position {} but getHashChain returns {} hashes",
                                    entry.interface_name,
                                    hash_idx,
                                    hashes.len()
                                );
                                status |= DUMP_BINDERIZED_ERROR | BAD_IMPL;
                            }
                        }
                        Err(e) => {
                            let _ = writeln!(
                                err,
                                "Warning: Skipping \"{}\": getHashChain failed: {}",
                                entry.interface_name, e
                            );
                            status |= DUMP_BINDERIZED_ERROR | TRANSACTION_ERROR;
                        }
                    }
                } else {
                    let _ = writeln!(
                        err,
                        "Warning: Skipping \"{}\": Interface name does not exist in interfaceChain.",
                        entry.interface_name
                    );
                    status |= DUMP_BINDERIZED_ERROR | BAD_IMPL;
                }
            }
            Err(e) => {
                let _ = writeln!(
                    err,
                    "Warning: Skipping \"{}\": interfaceChain fails: {}",
                    entry.interface_name, e
                );
                status |= DUMP_BINDERIZED_ERROR | TRANSACTION_ERROR;
            }
        }

        if status == OK {
            entry.service_status = ServiceStatus::Alive;
        }
        status
    }

    fn fetch_passthrough(&mut self, err: &mut dyn Write) -> Status {
        if !self.should_fetch(HalType::PassthroughClients) {
            return OK;
        }
        let Some(client) = self.client else {
            return NO_BINDERIZED_MANAGER;
        };

        let infos = match client.sm_debug_dump(self.ipc_timeout) {
            Ok(v) => v,
            Err(e) => {
                let _ = writeln!(
                    err,
                    "Error: Failed to call debugDump on defaultServiceManager(): {}",
                    e
                );
                return DUMP_PASSTHROUGH_ERROR;
            }
        };

        for info in infos {
            if info.client_pids.is_empty() {
                continue;
            }
            let server_pid = if info.client_pids.len() == 1 {
                info.client_pids[0]
            } else {
                NO_PID
            };
            self.passthrough_ref_table.add(TableEntry {
                interface_name: format!("{}/{}", info.interface_name, info.instance_name),
                transport: Transport::Passthrough,
                server_pid,
                client_pids: info.client_pids,
                arch: info.arch,
                ..Default::default()
            });
        }
        OK
    }

    fn fetch_all_libraries(&mut self) -> Status {
        if !self.should_fetch(HalType::PassthroughLibraries) {
            return OK;
        }
        let infos = enumerate_passthrough_libraries();
        let mut merged: BTreeMap<String, TableEntry> = BTreeMap::new();
        for info in infos {
            let key = format!("{}/{}", info.interface_name, info.instance_name);
            let entry = merged.entry(key.clone()).or_insert_with(|| TableEntry {
                interface_name: key,
                transport: Transport::Passthrough,
                client_pids: info.client_pids.clone(),
                ..Default::default()
            });
            entry.arch = entry.arch.merge(info.arch);
        }
        for (_, entry) in merged {
            self.implementations_table.add(entry);
        }
        OK
    }

    fn fetch_manifest_hals(&mut self) -> Status {
        if !self.should_fetch(HalType::VintfManifest) {
            return OK;
        }
        let db = self.ensure_vintf_db().clone();
        let mut status = OK;

        if !db.has_device_manifest {
            status |= VINTF_ERROR;
        } else {
            let mut entries: BTreeMap<String, TableEntry> = BTreeMap::new();
            for m in &db.device_manifest {
                let key = m.description();
                entries.entry(key.clone()).or_insert_with(|| TableEntry {
                    interface_name: key,
                    transport: m.transport,
                    arch: m.arch,
                    partition: Partition::Vendor,
                    service_status: ServiceStatus::Declared,
                    ..Default::default()
                });
            }
            for (_, entry) in entries {
                self.manifest_hals_table.add(entry);
            }
        }

        if !db.has_framework_manifest {
            status |= VINTF_ERROR;
        } else {
            let mut entries: BTreeMap<String, TableEntry> = BTreeMap::new();
            for m in &db.framework_manifest {
                let key = m.description();
                entries.entry(key.clone()).or_insert_with(|| TableEntry {
                    interface_name: key,
                    transport: m.transport,
                    arch: m.arch,
                    partition: Partition::System,
                    service_status: ServiceStatus::Declared,
                    ..Default::default()
                });
            }
            for (_, entry) in entries {
                self.manifest_hals_table.add(entry);
            }
        }

        status
    }

    fn fetch_lazy_hals(&mut self, err: &mut dyn Write) -> Status {
        if !self.should_fetch(HalType::LazyHals) {
            return OK;
        }
        let mut status = OK;
        let manifest_entries = self.manifest_hals_table.entries.clone();
        for me in manifest_entries {
            match me.transport {
                Transport::Hwbinder => {
                    if !self
                        .services_table
                        .entries
                        .iter()
                        .any(|e| e.interface_name == me.interface_name)
                    {
                        self.lazy_hals_table.add(me);
                    }
                }
                Transport::Passthrough => {
                    if !self.has_passthrough_entry(&me) {
                        self.lazy_hals_table.add(me);
                    }
                }
                Transport::Empty => {
                    let _ = write!(
                        err,
                        "Warning: unrecognized transport in VINTF manifest: {}",
                        me.transport
                    );
                    status |= VINTF_ERROR;
                }
            }
        }
        status
    }

    fn has_passthrough_entry(&self, entry: &TableEntry) -> bool {
        let Some(entry_fq) = FqInstance::parse(&entry.interface_name) else {
            return false;
        };
        for existing in &self.implementations_table.entries {
            let Some(existing_fq) =
                FqInstance::parse(get_package_and_version(&existing.interface_name))
            else {
                continue;
            };
            if entry_fq.package == existing_fq.package
                && entry_fq.version.minor_at_least(existing_fq.version)
            {
                return true;
            }
        }
        false
    }

    // -----------------------------------------------------------------------
    // Postprocess phase
    // -----------------------------------------------------------------------

    fn postprocess(&mut self, err: &mut dyn Write) {
        let db = self.ensure_vintf_db().clone();
        let list_types = self.list_types.clone();

        for ty in list_types {
            // Sort
            match self.sort_by {
                SortBy::Interface => {
                    self.table_mut(ty)
                        .entries
                        .sort_by(|a, b| a.interface_name.cmp(&b.interface_name));
                }
                SortBy::Pid => {
                    self.table_mut(ty)
                        .entries
                        .sort_by_key(|e| e.server_pid);
                }
                SortBy::None => {}
            }

            // Resolve cmdlines, remove dead clients, resolve partition and VINTF info
            let mut entries = std::mem::take(&mut self.table_mut(ty).entries);
            for entry in &mut entries {
                entry.server_cmdline = self.get_cmdline_cached(entry.server_pid);
                self.remove_dead_processes(&mut entry.client_pids);
                entry.client_cmdlines.clear();
                for &pid in &entry.client_pids {
                    entry.client_cmdlines.push(self.get_cmdline_cached(pid));
                }
                if entry.partition == Partition::Unknown {
                    entry.partition = self.get_partition_cached(entry.server_pid);
                }
                match db.get_vintf_info(&entry.interface_name, entry.transport, entry.arch) {
                    Ok(flags) => entry.vintf_info = flags,
                    Err(()) => {
                        let _ = writeln!(
                            err,
                            "Warning: Cannot parse '{}'; no VINTF info.",
                            entry.interface_name
                        );
                        entry.vintf_info = VINTF_INFO_EMPTY;
                    }
                }
            }
            self.table_mut(ty).entries = entries;
        }

        // Propagate arch from passthrough libraries to passthrough clients
        for pkg_entry in &self.implementations_table.entries {
            let pkg_part = pkg_entry
                .interface_name
                .split("::")
                .next()
                .unwrap_or("");
            let Some(pkg_fq) = FqInstance::parse(pkg_part) else {
                continue;
            };
            let pkg_ver = pkg_fq.package_and_version();
            for iface_entry in &mut self.passthrough_ref_table.entries {
                if iface_entry.arch != Arch::Empty {
                    continue;
                }
                let iface_part = split_first(&iface_entry.interface_name, '/').0;
                if let Some(iface_fq) = FqInstance::parse(iface_part) {
                    if iface_fq.package_and_version() == pkg_ver {
                        iface_entry.arch = pkg_entry.arch;
                    }
                }
            }
        }

        self.services_table.description =
            "| All HIDL binderized services (registered with hwservicemanager)".to_string();
        self.passthrough_ref_table.description = "\
| All HIDL interfaces getService() has ever returned as a passthrough interface;
| PIDs / processes shown below might be inaccurate because the process
| might have relinquished the interface or might have died.
| The Server / Server CMD column can be ignored.
| The Clients / Clients CMD column shows all process that have ever dlopen'ed 
| the library and successfully fetched the passthrough implementation."
            .to_string();
        self.implementations_table.description = "\
| All available HIDL passthrough implementations (all -impl.so files).
| These may return subclasses through their respective HIDL_FETCH_I* functions."
            .to_string();
        self.manifest_hals_table.description =
            "| All HIDL HALs that are in VINTF manifest.".to_string();
        self.lazy_hals_table.description = "\
| All HIDL HALs that are declared in VINTF manifest:
|    - as hwbinder HALs but are not registered to hwservicemanager, and
|    - as hwbinder/passthrough HALs with no implementation."
            .to_string();
    }

    // -----------------------------------------------------------------------
    // Dump phase
    // -----------------------------------------------------------------------

    fn dump(&self, out: &mut dyn Write, err: &mut dyn Write) -> Status {
        if let Some(ref path) = self.file_output_path {
            let file = match File::create(path) {
                Ok(f) => f,
                Err(_) => {
                    let _ = writeln!(err, "Could not open file '{}'.", path);
                    return IO_ERROR;
                }
            };
            sys::chown_shell(path);
            let mut writer = BufWriter::new(file);
            if self.vintf {
                self.dump_vintf(&mut writer, err);
            } else {
                self.dump_table(&mut writer);
            }
            let _ = writer.flush();
            return OK;
        }

        if self.vintf {
            self.dump_vintf(out, err);
        } else {
            self.dump_table(out);
        }
        OK
    }

    fn dump_table(&self, out: &mut dyn Write) {
        if self.neat {
            let mut merged = TextTable::default();
            for &ty in &self.list_types {
                let tt = self.table_ref(ty).create_text_table::<fn(&str) -> String>(true, None);
                merged.add_all(tt);
            }
            let _ = merged.dump(&mut *out);
            return;
        }

        for &ty in &self.list_types {
            let table = self.table_ref(ty);
            let tt = if self.emit_debug_info && ty == HalType::BinderizedServices {
                table.create_text_table(
                    false,
                    Some(|iname: &str| {
                        let mut buf = Vec::new();
                        let (iface, inst) = split_first(iname, '/');
                        emit_debug_info(
                            self.client,
                            iface,
                            inst,
                            &[],
                            ParentDebugInfoLevel::FqnameOnly,
                            &mut buf,
                            None,
                            self.ipc_timeout,
                        );
                        String::from_utf8_lossy(&buf).into_owned()
                    }),
                )
            } else {
                table.create_text_table::<fn(&str) -> String>(false, None)
            };
            let _ = tt.dump(&mut *out);
            let _ = writeln!(out);
        }
    }

    fn resolve_partition(process: Partition, fq: &FqInstance) -> Partition {
        if fq.in_package("vendor") || fq.in_package("com") {
            return Partition::Vendor;
        }
        if fq.in_package("android.frameworks")
            || fq.in_package("android.system")
            || fq.in_package("android.hidl")
        {
            return Partition::System;
        }
        if fq.in_package("android.hardware") {
            return if process != Partition::Unknown {
                process
            } else {
                Partition::Vendor
            };
        }
        process
    }

    fn add_entry_with_instance(
        &self,
        entry: &TableEntry,
        manifest: &mut SkeletonManifest,
        err: &mut dyn Write,
    ) -> bool {
        let Some(fq) = FqInstance::parse(&entry.interface_name) else {
            let _ = writeln!(
                err,
                "Warning: '{}' is not a valid FqInstance.",
                entry.interface_name
            );
            return false;
        };
        if fq.package == "android.hidl.base" {
            return true;
        }
        let partition = Self::resolve_partition(entry.partition, &fq);
        if partition == Partition::Unknown {
            let _ = writeln!(
                err,
                "Warning: Cannot guess the partition of FqInstance {}",
                fq.description()
            );
            return false;
        }
        if partition != self.vintf_partition {
            return true;
        }

        let arch = match entry.transport {
            Transport::Hwbinder => Arch::Empty,
            Transport::Passthrough => {
                if entry.arch == Arch::Empty {
                    let _ = write!(
                        err,
                        "Warning: '{}' doesn't have bitness info.",
                        entry.interface_name
                    );
                    return false;
                }
                entry.arch
            }
            Transport::Empty => {
                let _ = writeln!(
                    err,
                    "Warning: '{}' is not a valid transport.",
                    entry.transport
                );
                return false;
            }
        };

        if let Err(e) = manifest.insert(&fq, entry.transport, arch) {
            let _ = writeln!(err, "Warning: Cannot insert '{}: {}", fq.description(), e);
            return false;
        }
        true
    }

    fn add_entry_without_instance(
        entry: &TableEntry,
        manifest: &SkeletonManifest,
        err: &mut dyn Write,
    ) -> bool {
        let pkg_ver = get_package_and_version(&entry.interface_name);
        let (pkg, ver_str) = split_first(pkg_ver, '@');
        let Some(version) = Version::parse(ver_str) else {
            let _ = writeln!(
                err,
                "Warning: Cannot parse version '{}' for entry '{}'",
                ver_str, entry.interface_name
            );
            return false;
        };
        manifest.has_package_version(pkg, version)
    }

    fn dump_vintf(&self, out: &mut dyn Write, err: &mut dyn Write) {
        let mut manifest = SkeletonManifest::new(self.vintf_partition);
        let mut errors = Vec::new();

        for entry in &self.services_table.entries {
            if !self.add_entry_with_instance(entry, &mut manifest, err) {
                errors.push(entry.interface_name.clone());
            }
        }
        for entry in &self.passthrough_ref_table.entries {
            if !self.add_entry_with_instance(entry, &mut manifest, err) {
                errors.push(entry.interface_name.clone());
            }
        }
        for entry in &self.manifest_hals_table.entries {
            if !self.add_entry_with_instance(entry, &mut manifest, err) {
                errors.push(entry.interface_name.clone());
            }
        }

        let mut passthrough = Vec::new();
        for entry in &self.implementations_table.entries {
            if !Self::add_entry_without_instance(entry, &manifest, err) {
                passthrough.push(entry.interface_name.clone());
            }
        }

        let _ = writeln!(out, "<!-- ");
        let _ = writeln!(
            out,
            "    This is a skeleton {} manifest. Notes: ",
            manifest.schema_type_str()
        );
        let _ = write!(out, "{}", INIT_VINTF_NOTES);
        if !errors.is_empty() {
            let _ = writeln!(out);
            let _ = writeln!(out, "    The following HALs are not added; see warnings.");
            for e in &errors {
                let _ = writeln!(out, "        {}", e);
            }
        }
        if !passthrough.is_empty() {
            let _ = writeln!(out);
            let _ = writeln!(
                out,
                "    The following HALs are passthrough and no interface or instance "
            );
            let _ = writeln!(out, "    names can be inferred.");
            for e in &passthrough {
                let _ = writeln!(out, "        {}", e);
            }
        }
        let _ = writeln!(out, "-->");
        let _ = write!(out, "{}", manifest.to_xml());
    }
}
