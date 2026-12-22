//! Pure Rust PKZIP archive writer backed by raw `libz.so` FFI (`deflateInit2_`, `deflate`,
//! `deflateEnd`, `crc32`). Zero external Rust crates.
//! Supports `version.txt`, `main_entry.txt`, `bugreport-*.txt`, `FS/...`, `proto/...`,
//! `dumpstate_board.txt`, and AOSP problematic-extension renaming (`*.renamed`).

#![allow(dead_code)]

use std::ffi::{c_char, c_int, c_uint, c_ulong, c_void};
use std::fs::{self, File};
use std::io::{self, BufWriter, Read, Write};
use std::os::unix::io::RawFd;
use std::path::Path;

use crate::sys::{self, EINTR, POLLIN, PollFd, Tm};
use crate::{myloge, mylogi};

const Z_OK: c_int = 0;
const Z_STREAM_END: c_int = 1;
const Z_NO_FLUSH: c_int = 0;
const Z_FINISH: c_int = 4;
const Z_DEFLATED: c_int = 8;
const Z_DEFAULT_COMPRESSION: c_int = -1;
const Z_DEFAULT_STRATEGY: c_int = 0;
const MAX_WBITS_RAW: c_int = -15;
const DEF_MEM_LEVEL: c_int = 8;

const ZIP_LOCAL_HEADER_SIG: u32 = 0x0403_4b50;
const ZIP_CENTRAL_HEADER_SIG: u32 = 0x0201_4b50;
const ZIP_EOCD_SIG: u32 = 0x0605_4b50;
const ZIP_METHOD_STORED: u16 = 0;
const ZIP_METHOD_DEFLATE: u16 = 8;

const ZLIB_VERSION: &[u8] = b"1.2.13\0";

#[repr(C)]
struct ZStream {
    next_in: *const u8,
    avail_in: c_uint,
    total_in: c_ulong,
    next_out: *mut u8,
    avail_out: c_uint,
    total_out: c_ulong,
    msg: *const c_char,
    state: *mut c_void,
    zalloc: *mut c_void,
    zfree: *mut c_void,
    opaque: *mut c_void,
    data_type: c_int,
    adler: c_ulong,
    reserved: c_ulong,
}

#[link(name = "z")]
unsafe extern "C" {
    fn crc32(crc: c_ulong, buf: *const u8, len: c_uint) -> c_ulong;
    fn deflateInit2_(
        strm: *mut ZStream,
        level: c_int,
        method: c_int,
        window_bits: c_int,
        mem_level: c_int,
        strategy: c_int,
        version: *const c_char,
        stream_size: c_int,
    ) -> c_int;
    fn deflate(strm: *mut ZStream, flush: c_int) -> c_int;
    fn deflateEnd(strm: *mut ZStream) -> c_int;
}

const PROBLEMATIC_EXTENSIONS: &[&str] = &[
    ".ade", ".adp", ".bat", ".chm", ".cmd", ".com", ".cpl", ".exe", ".hta", ".ins", ".isp",
    ".jar", ".jse", ".lib", ".lnk", ".mde", ".msc", ".msp", ".mst", ".pif", ".scr", ".sct",
    ".shb", ".sys", ".vb", ".vbe", ".vbs", ".vxd", ".wsc", ".wsf", ".wsh",
];

fn sanitize_entry_name(entry_name: &str) -> String {
    let trimmed = entry_name.trim_start_matches('/');
    if let Some(dot_idx) = trimmed.rfind('.') {
        let ext = trimmed[dot_idx..].to_ascii_lowercase();
        if PROBLEMATIC_EXTENSIONS.contains(&ext.as_str()) {
            let renamed = format!("{}.renamed", trimmed);
            mylogi!("Renaming entry {} to {}", trimmed, renamed);
            return renamed;
        }
    }
    trimmed.to_string()
}

fn epoch_to_dos_time_date(epoch_secs: i64) -> (u16, u16) {
    let mut tm = Tm {
        tm_sec: 0,
        tm_min: 0,
        tm_hour: 0,
        tm_mday: 1,
        tm_mon: 0,
        tm_year: 80,
        tm_wday: 0,
        tm_yday: 0,
        tm_isdst: 0,
        tm_gmtoff: 0,
        tm_zone: std::ptr::null(),
    };
    unsafe {
        if sys::localtime_r(&epoch_secs, &mut tm).is_null() {
            return (0, (1 << 5) | 1);
        }
    }
    let year = (tm.tm_year + 1900).clamp(1980, 2107) as u16;
    let month = (tm.tm_mon + 1).clamp(1, 12) as u16;
    let day = tm.tm_mday.clamp(1, 31) as u16;
    let hour = tm.tm_hour.clamp(0, 23) as u16;
    let min = tm.tm_min.clamp(0, 59) as u16;
    let sec = (tm.tm_sec.clamp(0, 59) / 2) as u16;

    let dos_time = (hour << 11) | (min << 5) | sec;
    let dos_date = ((year - 1980) << 9) | (month << 5) | day;
    (dos_time, dos_date)
}

fn deflate_raw(input: &[u8]) -> io::Result<(Vec<u8>, u32)> {
    let crc = unsafe { crc32(0, input.as_ptr(), input.len() as c_uint) } as u32;
    if input.is_empty() {
        return Ok((Vec::new(), crc));
    }

    let mut strm: ZStream = unsafe { std::mem::zeroed() };
    let rc = unsafe {
        deflateInit2_(
            &mut strm,
            Z_DEFAULT_COMPRESSION,
            Z_DEFLATED,
            MAX_WBITS_RAW,
            DEF_MEM_LEVEL,
            Z_DEFAULT_STRATEGY,
            ZLIB_VERSION.as_ptr() as *const c_char,
            std::mem::size_of::<ZStream>() as c_int,
        )
    };
    if rc != Z_OK {
        return Err(io::Error::new(
            io::ErrorKind::Other,
            format!("deflateInit2_ failed: {}", rc),
        ));
    }

    let mut out = Vec::with_capacity((input.len() / 2).max(256));
    let mut chunk = [0u8; 32768];
    strm.next_in = input.as_ptr();
    strm.avail_in = input.len() as c_uint;

    loop {
        strm.next_out = chunk.as_mut_ptr();
        strm.avail_out = chunk.len() as c_uint;
        let ret = unsafe { deflate(&mut strm, Z_FINISH) };
        let produced = chunk.len() - strm.avail_out as usize;
        out.extend_from_slice(&chunk[..produced]);
        if ret == Z_STREAM_END {
            break;
        }
        if ret != Z_OK {
            unsafe {
                deflateEnd(&mut strm);
            }
            return Err(io::Error::new(
                io::ErrorKind::Other,
                format!("deflate failed: {}", ret),
            ));
        }
    }

    unsafe {
        deflateEnd(&mut strm);
    }
    Ok((out, crc))
}

struct CentralEntry {
    name: Vec<u8>,
    method: u16,
    dos_time: u16,
    dos_date: u16,
    crc32: u32,
    comp_size: u32,
    uncomp_size: u32,
    local_header_offset: u32,
}

pub struct ZipWriter {
    writer: BufWriter<File>,
    offset: u64,
    entries: Vec<CentralEntry>,
    default_mtime: i64,
}

impl ZipWriter {
    pub fn create(path: &str, default_mtime: i64) -> io::Result<Self> {
        sys::create_parent_dirs(path);
        let file = File::create(path)?;
        Ok(Self {
            writer: BufWriter::with_capacity(65536, file),
            offset: 0,
            entries: Vec::new(),
            default_mtime,
        })
    }

    pub fn add_text_entry(&mut self, entry_name: &str, content: &str) -> io::Result<()> {
        self.add_bytes_entry(entry_name, content.as_bytes(), self.default_mtime)
    }

    pub fn add_bytes_entry(
        &mut self,
        entry_name: &str,
        data: &[u8],
        mtime: i64,
    ) -> io::Result<()> {
        let valid_name = sanitize_entry_name(entry_name);
        let name_bytes = valid_name.into_bytes();
        let (dos_time, dos_date) = epoch_to_dos_time_date(mtime);

        let (method, payload, crc) = if data.is_empty() {
            (ZIP_METHOD_STORED, Vec::new(), 0u32)
        } else {
            let (compressed, crc) = deflate_raw(data)?;
            if compressed.len() < data.len() {
                (ZIP_METHOD_DEFLATE, compressed, crc)
            } else {
                (ZIP_METHOD_STORED, data.to_vec(), crc)
            }
        };

        let local_offset = self.offset as u32;
        let comp_size = payload.len() as u32;
        let uncomp_size = data.len() as u32;

        // Write Local File Header (30 bytes + filename)
        let mut hdr = [0u8; 30];
        hdr[0..4].copy_from_slice(&ZIP_LOCAL_HEADER_SIG.to_le_bytes());
        hdr[4..6].copy_from_slice(&20u16.to_le_bytes()); // version needed: 2.0
        hdr[6..8].copy_from_slice(&0x0800u16.to_le_bytes()); // UTF-8 filename flag
        hdr[8..10].copy_from_slice(&method.to_le_bytes());
        hdr[10..12].copy_from_slice(&dos_time.to_le_bytes());
        hdr[12..14].copy_from_slice(&dos_date.to_le_bytes());
        hdr[14..18].copy_from_slice(&crc.to_le_bytes());
        hdr[18..22].copy_from_slice(&comp_size.to_le_bytes());
        hdr[22..26].copy_from_slice(&uncomp_size.to_le_bytes());
        hdr[26..28].copy_from_slice(&(name_bytes.len() as u16).to_le_bytes());
        hdr[28..30].copy_from_slice(&0u16.to_le_bytes());

        self.writer.write_all(&hdr)?;
        self.writer.write_all(&name_bytes)?;
        self.writer.write_all(&payload)?;

        self.offset += (30 + name_bytes.len() + payload.len()) as u64;

        self.entries.push(CentralEntry {
            name: name_bytes,
            method,
            dos_time,
            dos_date,
            crc32: crc,
            comp_size,
            uncomp_size,
            local_header_offset: local_offset,
        });

        Ok(())
    }

    pub fn add_file_entry(&mut self, entry_name: &str, file_path: &str) -> io::Result<()> {
        let mut file = File::open(file_path)?;
        let mtime = sys::file_mtime(file_path, self.default_mtime);
        let mut buf = Vec::new();
        file.read_to_end(&mut buf)?;
        self.add_bytes_entry(entry_name, &buf, mtime)
    }

    pub fn add_fd_entry(
        &mut self,
        entry_name: &str,
        fd: RawFd,
        timeout_ms: i32,
        mtime: i64,
    ) -> io::Result<()> {
        let mut data = Vec::new();
        let mut chunk = [0u8; 65536];
        let deadline_ns = if timeout_ms > 0 {
            Some(sys::nanotime() + (timeout_ms as u64) * 1_000_000)
        } else {
            None
        };

        loop {
            if let Some(dl) = deadline_ns {
                let now = sys::nanotime();
                if now >= dl {
                    return Err(io::Error::new(
                        io::ErrorKind::TimedOut,
                        format!("Timed out reading zip entry {}", entry_name),
                    ));
                }
                let rem_ms = ((dl - now) / 1_000_000).min(i32::MAX as u64) as c_int;
                let mut pfd = PollFd {
                    fd,
                    events: POLLIN,
                    revents: 0,
                };
                let r = unsafe { sys::poll(&mut pfd, 1, rem_ms) };
                if r < 0 && sys::errno() == EINTR {
                    continue;
                }
                if r <= 0 {
                    return Err(io::Error::new(
                        io::ErrorKind::TimedOut,
                        format!("Poll timed out reading zip entry {}", entry_name),
                    ));
                }
            }

            let n = unsafe { sys::read(fd, chunk.as_mut_ptr() as *mut c_void, chunk.len()) };
            if n < 0 {
                if sys::errno() == EINTR {
                    continue;
                }
                return Err(io::Error::last_os_error());
            }
            if n == 0 {
                break;
            }
            data.extend_from_slice(&chunk[..n as usize]);
        }

        self.add_bytes_entry(entry_name, &data, mtime)
    }

    /// Recursively or non-recursively copies a filesystem directory into `FS/<dir>/...`.
    pub fn add_dir(&mut self, dir_path: &str, recursive: bool) {
        let root = Path::new(dir_path);
        if !root.is_dir() {
            return;
        }
        self.add_dir_inner(root, recursive);
    }

    fn add_dir_inner(&mut self, dir: &Path, recursive: bool) {
        let rd = match fs::read_dir(dir) {
            Ok(r) => r,
            Err(_) => return,
        };
        let mut paths: Vec<_> = rd.filter_map(|e| e.ok().map(|e| e.path())).collect();
        paths.sort();

        for path in paths {
            let meta = match fs::symlink_metadata(&path) {
                Ok(m) => m,
                Err(_) => continue,
            };
            if meta.file_type().is_symlink() {
                continue;
            }
            if meta.is_dir() {
                if recursive {
                    self.add_dir_inner(&path, true);
                }
            } else if meta.is_file() {
                let full = path.to_string_lossy();
                let zip_entry = format!("FS/{}", full.trim_start_matches('/'));
                if let Err(e) = self.add_file_entry(&zip_entry, &full) {
                    myloge!("Failed to add {} to zip: {}", full, e);
                }
            }
        }
    }

    /// Writes the Central Directory and End of Central Directory record, then flushes.
    pub fn finish(mut self) -> io::Result<()> {
        let cd_offset = self.offset as u32;
        let mut cd_size: u64 = 0;

        for e in &self.entries {
            let mut ch = [0u8; 46];
            ch[0..4].copy_from_slice(&ZIP_CENTRAL_HEADER_SIG.to_le_bytes());
            ch[4..6].copy_from_slice(&0x0314u16.to_le_bytes()); // Unix, 2.0
            ch[6..8].copy_from_slice(&20u16.to_le_bytes());
            ch[8..10].copy_from_slice(&0x0800u16.to_le_bytes());
            ch[10..12].copy_from_slice(&e.method.to_le_bytes());
            ch[12..14].copy_from_slice(&e.dos_time.to_le_bytes());
            ch[14..16].copy_from_slice(&e.dos_date.to_le_bytes());
            ch[16..20].copy_from_slice(&e.crc32.to_le_bytes());
            ch[20..24].copy_from_slice(&e.comp_size.to_le_bytes());
            ch[24..28].copy_from_slice(&e.uncomp_size.to_le_bytes());
            ch[28..30].copy_from_slice(&(e.name.len() as u16).to_le_bytes());
            ch[30..32].copy_from_slice(&0u16.to_le_bytes());
            ch[32..34].copy_from_slice(&0u16.to_le_bytes());
            ch[34..36].copy_from_slice(&0u16.to_le_bytes());
            ch[36..38].copy_from_slice(&0u16.to_le_bytes());
            ch[38..42].copy_from_slice(&(0o100644u32 << 16).to_le_bytes());
            ch[42..46].copy_from_slice(&e.local_header_offset.to_le_bytes());

            self.writer.write_all(&ch)?;
            self.writer.write_all(&e.name)?;
            cd_size += (46 + e.name.len()) as u64;
        }

        let count = self.entries.len().min(u16::MAX as usize) as u16;
        let mut eocd = [0u8; 22];
        eocd[0..4].copy_from_slice(&ZIP_EOCD_SIG.to_le_bytes());
        eocd[4..6].copy_from_slice(&0u16.to_le_bytes());
        eocd[6..8].copy_from_slice(&0u16.to_le_bytes());
        eocd[8..10].copy_from_slice(&count.to_le_bytes());
        eocd[10..12].copy_from_slice(&count.to_le_bytes());
        eocd[12..16].copy_from_slice(&(cd_size as u32).to_le_bytes());
        eocd[16..20].copy_from_slice(&cd_offset.to_le_bytes());
        eocd[20..22].copy_from_slice(&0u16.to_le_bytes());

        self.writer.write_all(&eocd)?;
        self.writer.flush()?;
        Ok(())
    }
}
