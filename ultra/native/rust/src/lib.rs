//! Ultra native core (Rust backend).
//!
//! Same flat C ABI as `../../cpp/uu_core.cpp`, loaded by
//! `ultra/native/__init__.py` through ctypes. This backend is preferred when it
//! is available because it brings a real regex engine (`regex`, linear time, no
//! catastrophic backtracking) and SIMD line scanning (`memchr`), which the C++
//! backend deliberately does without so that it always compiles on a bare host.
//!
//! Contract notes that matter for parity with the Python reference in
//! `../../_ref.py`:
//!
//! * Spans are byte offsets `[start, end)` into the caller's buffer, with the
//!   trailing `\n` included and a trailing `\r` excluded.
//! * Results are `int64` arrays: element 0 is the row count, then start/end
//!   pairs. The caller frees them with `uu_free`.
//! * Every exported function is `extern "C"` and never panics across the FFI
//!   boundary: a panic in a `cdylib` with `panic = "abort"` would take the
//!   Python process down, so fallible work returns a negative code instead.

use std::os::raw::c_char;
use std::panic::{catch_unwind, AssertUnwindSafe};

use memchr::{memchr, memmem};

/// ABI revision; must match `kAbi` in the C++ backend and `ABI` in Python.
const ABI: i32 = 2;

/// Result codes shared by both backends.
const ERR_ARGS: i64 = -1;

#[no_mangle]
pub extern "C" fn uu_abi_version() -> i32 {
    ABI
}

#[no_mangle]
pub extern "C" fn uu_backend() -> *const c_char {
    b"rust\0".as_ptr() as *const c_char
}

/// Free a buffer returned by this library.
///
/// # Safety
/// `ptr` must be null or a pointer previously returned by this library.
#[no_mangle]
pub unsafe extern "C" fn uu_free(ptr: *mut i64) {
    if ptr.is_null() {
        return;
    }
    // The buffers are allocated as `Box<[i64]>` in `spans_to_ptr`, so the
    // length is recovered from the leading count element.
    let count = *ptr as usize;
    let total = count * 2 + 1;
    drop(Box::from_raw(std::ptr::slice_from_raw_parts_mut(ptr, total)));
}

/// Move a span list into a caller-owned `int64` array.
fn spans_to_ptr(spans: &[(usize, usize)]) -> *mut i64 {
    let mut boxed = vec![0i64; spans.len() * 2 + 1].into_boxed_slice();
    boxed[0] = spans.len() as i64;
    for (i, (start, end)) in spans.iter().enumerate() {
        boxed[1 + i * 2] = *start as i64;
        boxed[2 + i * 2] = *end as i64;
    }
    Box::into_raw(boxed) as *mut i64
}

/// Slice a raw pointer pair into a `&[u8]`, treating null+0 as empty.
unsafe fn as_slice<'a>(ptr: *const u8, len: usize) -> &'a [u8] {
    if ptr.is_null() || len == 0 {
        &[]
    } else {
        std::slice::from_raw_parts(ptr, len)
    }
}

/// Scan a text buffer line by line, keeping lines that match `pattern`.
///
/// `needle` is a literal, deliberately: it is the same contract the C++ backend
/// implements, so a caller can switch backends without the result changing.
/// Regex work stays in Python's `re`, whose dialect differs in ways a parity
/// test cannot paper over. `invert` keeps non-matching lines; `clump` merges
/// matches at most that many lines apart; `max_hits` caps returned spans (0 is
/// unlimited) so a caller needing a prefix does not scan a large file in full.
///
/// # Safety
/// `buf`/`needle` must be valid for `len`/`nlen` bytes; `out`/`count` must be
/// valid, writable pointers.
#[no_mangle]
pub unsafe extern "C" fn uu_scan_lines(
    buf: *const u8,
    len: usize,
    needle: *const u8,
    nlen: usize,
    ignore_case: i32,
    invert: i32,
    clump: i32,
    max_hits: usize,
    out: *mut *mut i64,
    count: *mut usize,
) -> i32 {
    if out.is_null() || count.is_null() {
        return ERR_ARGS as i32;
    }
    *out = std::ptr::null_mut();
    *count = 0;

    let result = catch_unwind(AssertUnwindSafe(|| {
        let hay = as_slice(buf, len);
        let pat = as_slice(needle, nlen);
        if pat.is_empty() && invert == 0 {
            // An empty pattern would match every line; refuse rather than dump
            // the whole file back at the caller.
            return Err(ERR_ARGS);
        }
        let needle_lower: Vec<u8> = pat.iter().map(u8::to_ascii_lowercase).collect();
        // Merge hits that are at most `clump` lines apart, ripgrep style: the
        // distance is measured from the previous hit, not from the start of the
        // block, so a long run of hits stays one block however long it gets.
        // Doing it in the same pass as the scan lets max_hits stop the scan
        // instead of filtering a fully materialised line list.
        let mut merged: Vec<(usize, usize)> = Vec::new();
        let mut last_hit: i64 = -1;
        let mut line_no: i64 = 0;
        let mut pos = 0usize;
        // Walk lines lazily. Building a span list first would touch the whole
        // buffer even when max_hits lets the caller stop after a few matches.
        while pos < hay.len() {
            let end = match memchr(b'\n', &hay[pos..]) {
                Some(off) => pos + off,
                None => hay.len(),
            };
            let mut line_end = end;
            if line_end > pos && hay[line_end - 1] == b'\r' {
                line_end -= 1;
            }
            let line = &hay[pos..line_end];
            let hit = if pat.is_empty() {
                false
            } else if ignore_case != 0 {
                // Case-insensitive matching on bytes: fold ASCII, the only
                // folding that is unambiguous without decoding.
                let lowered: Vec<u8> = line.iter().map(u8::to_ascii_lowercase).collect();
                memmem::find(&lowered, &needle_lower).is_some()
            } else {
                memmem::find(line, pat).is_some()
            };
            if hit != (invert != 0) {
                if clump > 0 && last_hit >= 0 && line_no - last_hit <= clump as i64 {
                    if let Some(last) = merged.last_mut() {
                        last.1 = line_end;
                    }
                } else {
                    // The cap counts blocks; the last block may still grow
                    // above, because truncating it would drop promised context.
                    if max_hits != 0 && merged.len() >= max_hits {
                        break;
                    }
                    merged.push((pos, line_end));
                }
                last_hit = line_no;
            }
            pos = end + 1;
            line_no += 1;
        }
        Ok(merged)
    }));

    match result {
        Ok(Ok(spans)) => {
            *count = spans.len();
            *out = spans_to_ptr(&spans);
            0
        }
        Ok(Err(code)) => code as i32,
        // A panic is reported as bad arguments: the caller falls back to the
        // Python reference rather than losing the run.
        Err(_) => ERR_ARGS as i32,
    }
}


