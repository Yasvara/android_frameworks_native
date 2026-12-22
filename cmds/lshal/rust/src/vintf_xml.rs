// Copyright (C) 2026 The Android Open Source Project
// SPDX-License-Identifier: Apache-2.0

//! Pure Rust VINTF XML parser, manifest/matrix matcher, FQName/FqInstance parser,
//! and skeleton VINTF manifest serializer (`--init-vintf`).
//! Zero external crates.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

use crate::table::{
    Arch, Partition, Transport, DEVICE_MANIFEST, DEVICE_MATRIX, FRAMEWORK_MANIFEST,
    FRAMEWORK_MATRIX, VINTF_INFO_EMPTY,
};

// ---------------------------------------------------------------------------
// Version & FqInstance / FQName parser
// ---------------------------------------------------------------------------

#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Version {
    pub major: u32,
    pub minor: u32,
}

impl Version {
    pub fn parse(s: &str) -> Option<Self> {
        let (maj, min) = s.trim().split_once('.')?;
        let major = maj.parse::<u32>().ok()?;
        let minor = min.parse::<u32>().ok()?;
        Some(Self { major, minor })
    }

    /// True if `self.major == other.major && self.minor >= other.minor`.
    pub fn minor_at_least(self, other: Version) -> bool {
        self.major == other.major && self.minor >= other.minor
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct VersionRange {
    pub major: u32,
    pub min_minor: u32,
    pub max_minor: u32,
}

impl VersionRange {
    /// Parse `M.m` or `M.m1-m2`.
    pub fn parse(s: &str) -> Option<Self> {
        let (maj_str, rest) = s.trim().split_once('.')?;
        let major = maj_str.parse::<u32>().ok()?;
        if let Some((min_s, max_s)) = rest.split_once('-') {
            let min_minor = min_s.parse::<u32>().ok()?;
            let max_minor = max_s.parse::<u32>().ok()?;
            if min_minor <= max_minor {
                Some(Self {
                    major,
                    min_minor,
                    max_minor,
                })
            } else {
                None
            }
        } else {
            let minor = rest.parse::<u32>().ok()?;
            Some(Self {
                major,
                min_minor: minor,
                max_minor: minor,
            })
        }
    }

    pub fn contains(self, v: Version) -> bool {
        v.major == self.major && v.minor >= self.min_minor && v.minor <= self.max_minor
    }
}

fn is_valid_ident(s: &str) -> bool {
    let mut chars = s.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    if !(first.is_ascii_alphabetic() || first == '_') {
        return false;
    }
    chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
}

fn is_valid_package(pkg: &str) -> bool {
    !pkg.is_empty() && pkg.split('.').all(is_valid_ident)
}

/// Parsed HIDL FQName / FqInstance:
/// `package@major.minor[::IInterface[/instance]]`
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FqInstance {
    pub package: String,
    pub version: Version,
    pub interface: Option<String>,
    pub instance: Option<String>,
}

impl FqInstance {
    pub fn parse(input: &str) -> Option<Self> {
        let (left, instance) = match input.split_once('/') {
            Some((l, inst)) => {
                if inst.is_empty() {
                    return None;
                }
                (l, Some(inst.to_string()))
            }
            None => (input, None),
        };

        let (pkg_ver, interface) = match left.split_once("::") {
            Some((pv, iface)) => {
                if !is_valid_ident(iface) {
                    return None;
                }
                (pv, Some(iface.to_string()))
            }
            None => {
                if instance.is_some() {
                    return None;
                }
                (left, None)
            }
        };

        let (pkg, ver_str) = pkg_ver.split_once('@')?;
        if !is_valid_package(pkg) {
            return None;
        }
        let version = Version::parse(ver_str)?;

        Some(Self {
            package: pkg.to_string(),
            version,
            interface,
            instance,
        })
    }

    /// Strict validation for `lshal debug <interface>` and `lshal wait <interface>`:
    /// must be fully qualified `package@major.minor::IInterface` (no instance part here).
    pub fn is_valid_fq_interface(iface_part: &str) -> bool {
        match Self::parse(iface_part) {
            Some(fq) => fq.interface.is_some() && fq.instance.is_none(),
            None => false,
        }
    }

    pub fn in_package(&self, prefix: &str) -> bool {
        self.package == prefix
            || (self.package.starts_with(prefix)
                && self.package.as_bytes().get(prefix.len()) == Some(&b'.'))
    }

    pub fn package_and_version(&self) -> String {
        format!("{}@{}.{}", self.package, self.version.major, self.version.minor)
    }

    pub fn description(&self) -> String {
        match (&self.interface, &self.instance) {
            (Some(iface), Some(inst)) => format!(
                "{}@{}.{}::{}/{}",
                self.package, self.version.major, self.version.minor, iface, inst
            ),
            (Some(iface), None) => format!(
                "{}@{}.{}::{}",
                self.package, self.version.major, self.version.minor, iface
            ),
            _ => self.package_and_version(),
        }
    }
}

pub fn split_first(s: &str, delim: char) -> (&str, &str) {
    match s.split_once(delim) {
        Some((a, b)) => (a, b),
        None => (s, ""),
    }
}

pub fn get_package_and_version(fq_instance: &str) -> &str {
    split_first(fq_instance, ':').0
}

// ---------------------------------------------------------------------------
// Minimal Pure Rust XML DOM Parser
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
struct XmlNode {
    tag: String,
    attrs: BTreeMap<String, String>,
    children: Vec<XmlNode>,
    text: String,
}

impl XmlNode {
    fn attr(&self, name: &str) -> Option<&str> {
        self.attrs.get(name).map(|s| s.as_str())
    }

    fn children_by_tag<'a>(&'a self, tag: &'a str) -> impl Iterator<Item = &'a XmlNode> {
        self.children.iter().filter(move |c| c.tag == tag)
    }

    fn child_text(&self, tag: &str) -> Option<&str> {
        self.children
            .iter()
            .find(|c| c.tag == tag)
            .map(|c| c.text.trim())
    }
}

struct XmlParser<'a> {
    src: &'a [u8],
    pos: usize,
}

impl<'a> XmlParser<'a> {
    fn new(input: &'a str) -> Self {
        Self {
            src: input.as_bytes(),
            pos: 0,
        }
    }

    fn skip_ws(&mut self) {
        while self.pos < self.src.len() && self.src[self.pos].is_ascii_whitespace() {
            self.pos += 1;
        }
    }

    fn starts_with(&self, pat: &[u8]) -> bool {
        self.src[self.pos..].starts_with(pat)
    }

    fn skip_misc(&mut self) {
        loop {
            self.skip_ws();
            if self.starts_with(b"<!--") {
                self.pos += 4;
                while self.pos + 3 <= self.src.len() && !self.starts_with(b"-->") {
                    self.pos += 1;
                }
                if self.starts_with(b"-->") {
                    self.pos += 3;
                }
            } else if self.starts_with(b"<?") {
                self.pos += 2;
                while self.pos + 2 <= self.src.len() && !self.starts_with(b"?>") {
                    self.pos += 1;
                }
                if self.starts_with(b"?>") {
                    self.pos += 2;
                }
            } else if self.starts_with(b"<!DOCTYPE") {
                self.pos += 9;
                while self.pos < self.src.len() && self.src[self.pos] != b'>' {
                    self.pos += 1;
                }
                if self.pos < self.src.len() {
                    self.pos += 1;
                }
            } else {
                break;
            }
        }
    }

    fn parse_name(&mut self) -> Option<String> {
        let start = self.pos;
        while self.pos < self.src.len() {
            let b = self.src[self.pos];
            if b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b':' | b'.') {
                self.pos += 1;
            } else {
                break;
            }
        }
        if self.pos == start {
            None
        } else {
            Some(String::from_utf8_lossy(&self.src[start..self.pos]).into_owned())
        }
    }

    fn parse_attr_value(&mut self) -> Option<String> {
        self.skip_ws();
        if self.pos >= self.src.len() {
            return None;
        }
        let quote = self.src[self.pos];
        if quote != b'"' && quote != b'\'' {
            return None;
        }
        self.pos += 1;
        let start = self.pos;
        while self.pos < self.src.len() && self.src[self.pos] != quote {
            self.pos += 1;
        }
        let raw = String::from_utf8_lossy(&self.src[start..self.pos]);
        if self.pos < self.src.len() {
            self.pos += 1;
        }
        Some(decode_xml_entities(&raw))
    }

    fn parse_element(&mut self) -> Option<XmlNode> {
        self.skip_misc();
        if !self.starts_with(b"<") || self.starts_with(b"</") {
            return None;
        }
        self.pos += 1;
        let tag = self.parse_name()?;
        let mut attrs = BTreeMap::new();

        loop {
            self.skip_ws();
            if self.pos >= self.src.len() {
                return None;
            }
            if self.starts_with(b"/>") {
                self.pos += 2;
                return Some(XmlNode {
                    tag,
                    attrs,
                    children: Vec::new(),
                    text: String::new(),
                });
            }
            if self.src[self.pos] == b'>' {
                self.pos += 1;
                break;
            }
            let attr_name = self.parse_name()?;
            self.skip_ws();
            if self.pos < self.src.len() && self.src[self.pos] == b'=' {
                self.pos += 1;
                let val = self.parse_attr_value()?;
                attrs.insert(attr_name, val);
            }
        }

        let mut children = Vec::new();
        let mut text = String::new();

        while self.pos < self.src.len() {
            if self.starts_with(b"<!--") {
                self.skip_misc();
                continue;
            }
            if self.starts_with(b"</") {
                self.pos += 2;
                let _closing = self.parse_name();
                self.skip_ws();
                if self.pos < self.src.len() && self.src[self.pos] == b'>' {
                    self.pos += 1;
                }
                break;
            }
            if self.src[self.pos] == b'<' {
                if let Some(child) = self.parse_element() {
                    children.push(child);
                } else {
                    // Recover past malformed tag
                    self.pos += 1;
                }
            } else {
                let start = self.pos;
                while self.pos < self.src.len() && self.src[self.pos] != b'<' {
                    self.pos += 1;
                }
                let chunk = String::from_utf8_lossy(&self.src[start..self.pos]);
                text.push_str(&decode_xml_entities(&chunk));
            }
        }

        Some(XmlNode {
            tag,
            attrs,
            children,
            text,
        })
    }
}

fn decode_xml_entities(s: &str) -> String {
    if !s.contains('&') {
        return s.to_string();
    }
    s.replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&apos;", "'")
        .replace("&amp;", "&")
}

fn parse_xml_root(xml: &str) -> Option<XmlNode> {
    let mut parser = XmlParser::new(xml);
    parser.parse_element()
}

// ---------------------------------------------------------------------------
// VINTF Manifest & Compatibility Matrix Data Model
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct ManifestInstance {
    pub package: String,
    pub version: Version,
    pub interface: String,
    pub instance: String,
    pub transport: Transport,
    pub arch: Arch,
}

impl ManifestInstance {
    pub fn description(&self) -> String {
        format!(
            "{}@{}.{}::{}/{}",
            self.package, self.version.major, self.version.minor, self.interface, self.instance
        )
    }

    pub fn matches(&self, fq: &FqInstance, transport: Transport, arch: Arch) -> bool {
        if self.package != fq.package || self.version != fq.version {
            return false;
        }
        if self.transport != transport {
            return false;
        }
        if transport != Transport::Hwbinder && !self.arch.contains(arch) {
            return false;
        }
        if let Some(ref iface) = fq.interface {
            if &self.interface != iface {
                return false;
            }
        }
        if let Some(ref inst) = fq.instance {
            if &self.instance != inst {
                return false;
            }
        }
        true
    }
}

#[derive(Clone, Debug)]
pub struct MatrixInstance {
    pub package: String,
    pub version_range: VersionRange,
    pub interface: String,
    pub instance: String,
    pub is_regex: bool,
}

impl MatrixInstance {
    pub fn matches(&self, fq: &FqInstance) -> bool {
        if self.package != fq.package || !self.version_range.contains(fq.version) {
            return false;
        }
        if let Some(ref iface) = fq.interface {
            if &self.interface != iface {
                return false;
            }
        }
        if let Some(ref inst) = fq.instance {
            if self.is_regex {
                if !simple_regex_full_match(&self.instance, inst) {
                    return false;
                }
            } else if &self.instance != inst {
                return false;
            }
        }
        true
    }
}

/// Lightweight full-string regex matcher supporting common VINTF `<regex-instance>` patterns
/// (`.`, `*`, `+`, `?`, `[a-z0-9_-]`, `|`, `^`, `$`, `\.`, `\d`, `\w`).
fn simple_regex_full_match(pattern: &str, text: &str) -> bool {
    let pat = pattern.trim_start_matches('^').trim_end_matches('$');
    for branch in pat.split('|') {
        if regex_match_here(branch.as_bytes(), text.as_bytes()) {
            return true;
        }
    }
    false
}

fn regex_match_here(pat: &[u8], text: &[u8]) -> bool {
    if pat.is_empty() {
        return text.is_empty();
    }
    let (atom_len, next_idx) = parse_regex_atom(pat);
    let quant = pat.get(next_idx).copied();
    match quant {
        Some(b'*') => {
            let rest = &pat[next_idx + 1..];
            if regex_match_here(rest, text) {
                return true;
            }
            let mut i = 0;
            while i < text.len() && regex_atom_matches(&pat[..atom_len], text[i]) {
                i += 1;
                if regex_match_here(rest, &text[i..]) {
                    return true;
                }
            }
            false
        }
        Some(b'+') => {
            let rest = &pat[next_idx + 1..];
            let mut i = 0;
            while i < text.len() && regex_atom_matches(&pat[..atom_len], text[i]) {
                i += 1;
                if regex_match_here(rest, &text[i..]) {
                    return true;
                }
            }
            false
        }
        Some(b'?') => {
            let rest = &pat[next_idx + 1..];
            if regex_match_here(rest, text) {
                return true;
            }
            !text.is_empty()
                && regex_atom_matches(&pat[..atom_len], text[0])
                && regex_match_here(rest, &text[1..])
        }
        _ => {
            !text.is_empty()
                && regex_atom_matches(&pat[..atom_len], text[0])
                && regex_match_here(&pat[next_idx..], &text[1..])
        }
    }
}

fn parse_regex_atom(pat: &[u8]) -> (usize, usize) {
    if pat[0] == b'\\' && pat.len() >= 2 {
        (2, 2)
    } else if pat[0] == b'[' {
        if let Some(end) = pat.iter().position(|&b| b == b']') {
            (end + 1, end + 1)
        } else {
            (1, 1)
        }
    } else {
        (1, 1)
    }
}

fn regex_atom_matches(atom: &[u8], ch: u8) -> bool {
    if atom.len() == 1 {
        return atom[0] == b'.' || atom[0] == ch;
    }
    if atom[0] == b'\\' && atom.len() == 2 {
        return match atom[1] {
            b'd' => ch.is_ascii_digit(),
            b'w' => ch.is_ascii_alphanumeric() || ch == b'_',
            b's' => ch.is_ascii_whitespace(),
            lit => ch == lit,
        };
    }
    if atom[0] == b'[' && atom.last() == Some(&b']') && atom.len() >= 3 {
        let mut inner = &atom[1..atom.len() - 1];
        let negate = if inner.first() == Some(&b'^') {
            inner = &inner[1..];
            true
        } else {
            false
        };
        let mut matched = false;
        let mut i = 0;
        while i < inner.len() {
            if i + 2 < inner.len() && inner[i + 1] == b'-' {
                if ch >= inner[i] && ch <= inner[i + 2] {
                    matched = true;
                    break;
                }
                i += 3;
            } else {
                if ch == inner[i] {
                    matched = true;
                    break;
                }
                i += 1;
            }
        }
        return if negate { !matched } else { matched };
    }
    false
}

#[derive(Default, Clone, Debug)]
pub struct VintfDatabase {
    pub device_manifest: Vec<ManifestInstance>,
    pub framework_manifest: Vec<ManifestInstance>,
    pub device_matrix: Vec<MatrixInstance>,
    pub framework_matrix: Vec<MatrixInstance>,
    pub has_device_manifest: bool,
    pub has_framework_manifest: bool,
}

impl VintfDatabase {
    pub fn load_from_system() -> Self {
        let mut db = Self::default();

        // Device manifests: /vendor/etc/vintf/manifest.xml, /vendor/etc/vintf/manifest/*.xml,
        // /odm/etc/vintf/manifest.xml, /odm/etc/vintf/manifest/*.xml, legacy paths
        let device_files = collect_xml_paths(
            &[
                "/vendor/etc/vintf/manifest.xml",
                "/vendor/manifest.xml",
                "/odm/etc/vintf/manifest.xml",
                "/odm/etc/manifest.xml",
            ],
            &["/vendor/etc/vintf/manifest", "/odm/etc/vintf/manifest"],
        );
        for path in &device_files {
            if let Ok(xml) = fs::read_to_string(path) {
                if parse_manifest_xml(&xml, &mut db.device_manifest) {
                    db.has_device_manifest = true;
                }
            }
        }

        // Framework manifests: /system, /system_ext, /product
        let fw_files = collect_xml_paths(
            &[
                "/system/etc/vintf/manifest.xml",
                "/system/manifest.xml",
                "/system_ext/etc/vintf/manifest.xml",
                "/product/etc/vintf/manifest.xml",
            ],
            &[
                "/system/etc/vintf/manifest",
                "/system_ext/etc/vintf/manifest",
                "/product/etc/vintf/manifest",
            ],
        );
        for path in &fw_files {
            if let Ok(xml) = fs::read_to_string(path) {
                if parse_manifest_xml(&xml, &mut db.framework_manifest) {
                    db.has_framework_manifest = true;
                }
            }
        }

        // Device compatibility matrices
        let dev_matrices = collect_xml_paths(
            &[
                "/vendor/etc/vintf/compatibility_matrix.xml",
                "/vendor/compatibility_matrix.xml",
            ],
            &[],
        );
        for path in &dev_matrices {
            if let Ok(xml) = fs::read_to_string(path) {
                parse_matrix_xml(&xml, &mut db.device_matrix);
            }
        }

        // Framework compatibility matrices (including versioned compatibility_matrix.*.xml)
        let mut fw_matrices = collect_xml_paths(
            &[
                "/system/etc/vintf/compatibility_matrix.xml",
                "/system/compatibility_matrix.xml",
                "/system_ext/etc/vintf/compatibility_matrix.xml",
                "/product/etc/vintf/compatibility_matrix.xml",
            ],
            &[],
        );
        for dir in &[
            "/system/etc/vintf",
            "/system_ext/etc/vintf",
            "/product/etc/vintf",
        ] {
            if let Ok(entries) = fs::read_dir(dir) {
                for entry in entries.flatten() {
                    let fname = entry.file_name();
                    if let Some(s) = fname.to_str() {
                        if s.starts_with("compatibility_matrix.") && s.ends_with(".xml") {
                            fw_matrices.push(entry.path());
                        }
                    }
                }
            }
        }
        fw_matrices.sort();
        fw_matrices.dedup();
        for path in &fw_matrices {
            if let Ok(xml) = fs::read_to_string(path) {
                parse_matrix_xml(&xml, &mut db.framework_matrix);
            }
        }

        db
    }

    pub fn get_vintf_info(
        &self,
        fq_instance_name: &str,
        transport: Transport,
        arch: Arch,
    ) -> Result<u32, ()> {
        let fq = FqInstance::parse(fq_instance_name)
            .or_else(|| FqInstance::parse(get_package_and_version(fq_instance_name)))
            .ok_or(())?;

        let mut flags = VINTF_INFO_EMPTY;
        if self
            .device_manifest
            .iter()
            .any(|m| m.matches(&fq, transport, arch))
        {
            flags |= DEVICE_MANIFEST;
        }
        if self
            .framework_manifest
            .iter()
            .any(|m| m.matches(&fq, transport, arch))
        {
            flags |= FRAMEWORK_MANIFEST;
        }
        if self.device_matrix.iter().any(|m| m.matches(&fq)) {
            flags |= DEVICE_MATRIX;
        }
        if self.framework_matrix.iter().any(|m| m.matches(&fq)) {
            flags |= FRAMEWORK_MATRIX;
        }
        Ok(flags)
    }
}

fn collect_xml_paths(files: &[&str], dirs: &[&str]) -> Vec<PathBuf> {
    let mut out = Vec::new();
    for f in files {
        let p = Path::new(f);
        if p.is_file() {
            out.push(p.to_path_buf());
        }
    }
    for d in dirs {
        if let Ok(rd) = fs::read_dir(d) {
            let mut sub: Vec<PathBuf> = rd
                .flatten()
                .map(|e| e.path())
                .filter(|p| p.extension().and_then(|e| e.to_str()) == Some("xml"))
                .collect();
            sub.sort();
            out.extend(sub);
        }
    }
    out
}

fn parse_manifest_xml(xml: &str, out: &mut Vec<ManifestInstance>) -> bool {
    let Some(root) = parse_xml_root(xml) else {
        return false;
    };
    if root.tag != "manifest" {
        return false;
    }

    for hal in root.children_by_tag("hal") {
        let format = hal.attr("format").unwrap_or("hidl");
        if format != "hidl" {
            continue;
        }
        let Some(pkg) = hal.child_text("name") else {
            continue;
        };
        if pkg.is_empty() {
            continue;
        }

        let (transport, arch) = match hal.children_by_tag("transport").next() {
            Some(t_node) => {
                let t = match t_node.text.trim() {
                    "hwbinder" => Transport::Hwbinder,
                    "passthrough" => Transport::Passthrough,
                    _ => Transport::Empty,
                };
                let a = t_node.attr("arch").map(Arch::from_xml_attr).unwrap_or(Arch::Empty);
                (t, a)
            }
            None => (Transport::Empty, Arch::Empty),
        };

        let mut versions: Vec<Version> = Vec::new();
        for v_node in hal.children_by_tag("version") {
            if let Some(v) = Version::parse(&v_node.text) {
                versions.push(v);
            }
        }

        for iface_node in hal.children_by_tag("interface") {
            let Some(iface_name) = iface_node.child_text("name") else {
                continue;
            };
            for inst_node in iface_node.children_by_tag("instance") {
                let inst_name = inst_node.text.trim();
                if inst_name.is_empty() {
                    continue;
                }
                for &v in &versions {
                    out.push(ManifestInstance {
                        package: pkg.to_string(),
                        version: v,
                        interface: iface_name.to_string(),
                        instance: inst_name.to_string(),
                        transport,
                        arch,
                    });
                }
            }
        }

        // Also parse `<fqname>@M.m::IFoo/default</fqname>`
        for fq_node in hal.children_by_tag("fqname") {
            let txt = fq_node.text.trim();
            let full = if txt.starts_with('@') {
                format!("{}{}", pkg, txt)
            } else {
                txt.to_string()
            };
            if let Some(fq) = FqInstance::parse(&full) {
                if let (Some(iface), Some(inst)) = (fq.interface, fq.instance) {
                    out.push(ManifestInstance {
                        package: fq.package,
                        version: fq.version,
                        interface: iface,
                        instance: inst,
                        transport,
                        arch,
                    });
                }
            }
        }
    }

    true
}

fn parse_matrix_xml(xml: &str, out: &mut Vec<MatrixInstance>) {
    let Some(root) = parse_xml_root(xml) else {
        return;
    };
    if root.tag != "compatibility-matrix" {
        return;
    }

    for hal in root.children_by_tag("hal") {
        let format = hal.attr("format").unwrap_or("hidl");
        if format != "hidl" {
            continue;
        }
        let Some(pkg) = hal.child_text("name") else {
            continue;
        };
        if pkg.is_empty() {
            continue;
        }

        let mut ranges = Vec::new();
        for v_node in hal.children_by_tag("version") {
            if let Some(vr) = VersionRange::parse(&v_node.text) {
                ranges.push(vr);
            }
        }

        for iface_node in hal.children_by_tag("interface") {
            let Some(iface_name) = iface_node.child_text("name") else {
                continue;
            };
            for inst_node in iface_node.children_by_tag("instance") {
                let inst_name = inst_node.text.trim();
                if inst_name.is_empty() {
                    continue;
                }
                for &vr in &ranges {
                    out.push(MatrixInstance {
                        package: pkg.to_string(),
                        version_range: vr,
                        interface: iface_name.to_string(),
                        instance: inst_name.to_string(),
                        is_regex: false,
                    });
                }
            }
            for rx_node in iface_node.children_by_tag("regex-instance") {
                let rx_name = rx_node.text.trim();
                if rx_name.is_empty() {
                    continue;
                }
                for &vr in &ranges {
                    out.push(MatrixInstance {
                        package: pkg.to_string(),
                        version_range: vr,
                        interface: iface_name.to_string(),
                        instance: rx_name.to_string(),
                        is_regex: true,
                    });
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Skeleton VINTF Manifest Serializer (`--init-vintf`)
// ---------------------------------------------------------------------------

pub const INIT_VINTF_NOTES: &str = "\
    1. If a HAL is supported in both hwbinder and passthrough transport,\n\
       only hwbinder is shown.\n\
    2. It is likely that HALs in passthrough transport does not have\n\
       <interface> declared; users will have to write them by hand.\n\
    3. A HAL with lower minor version can be overridden by a HAL with\n\
       higher minor version if they have the same name and major version.\n\
    4. This output is intended for launch devices.\n\
       Upgrading devices should not use this tool to generate device\n\
       manifest and replace the existing manifest directly, but should\n\
       edit the existing manifest manually.\n\
       Specifically, devices which launched at Android O-MR1 or earlier\n\
       should not use the 'fqname' format for required HAL entries and\n\
       should instead use the legacy package, name, instance-name format\n\
       until they are updated.\n";

#[derive(Default)]
pub struct SkeletonManifest {
    pub partition: Partition,
    // Key: (package, transport, arch_xml_str) -> BTreeSet<"@M.m::Iface/inst">
    hals: BTreeMap<(String, Transport, Option<&'static str>), BTreeSet<String>>,
    // Track (package, version) already present for `add_entry_without_instance`
    present_pkg_vers: BTreeSet<(String, Version)>,
}

impl SkeletonManifest {
    pub fn new(partition: Partition) -> Self {
        Self {
            partition,
            ..Default::default()
        }
    }

    pub fn schema_type_str(&self) -> &'static str {
        if self.partition == Partition::System {
            "framework"
        } else {
            "device"
        }
    }

    pub fn insert(&mut self, fq: &FqInstance, transport: Transport, arch: Arch) -> Result<(), String> {
        let (Some(ref iface), Some(ref inst)) = (&fq.interface, &fq.instance) else {
            return Err("missing interface or instance".to_string());
        };
        let key = (fq.package.clone(), transport, arch.as_xml_attr());
        let fqname = format!(
            "@{}.{}::{}/{}",
            fq.version.major, fq.version.minor, iface, inst
        );
        self.hals.entry(key).or_default().insert(fqname);
        self.present_pkg_vers.insert((fq.package.clone(), fq.version));
        Ok(())
    }

    pub fn has_package_version(&self, package: &str, version: Version) -> bool {
        self.present_pkg_vers
            .contains(&(package.to_string(), version))
    }

    pub fn to_xml(&self) -> String {
        let mut s = String::new();
        s.push_str(&format!(
            "<manifest version=\"1.0\" type=\"{}\">\n",
            self.schema_type_str()
        ));
        for ((pkg, transport, arch_attr), fqnames) in &self.hals {
            s.push_str("    <hal format=\"hidl\">\n");
            s.push_str(&format!("        <name>{}</name>\n", pkg));
            match arch_attr {
                Some(a) => s.push_str(&format!(
                    "        <transport arch=\"{}\">{}</transport>\n",
                    a, transport
                )),
                None => s.push_str(&format!("        <transport>{}</transport>\n", transport)),
            }
            for fq in fqnames {
                s.push_str(&format!("        <fqname>{}</fqname>\n", fq));
            }
            s.push_str("    </hal>\n");
        }
        s.push_str("</manifest>\n");
        s
    }
}
