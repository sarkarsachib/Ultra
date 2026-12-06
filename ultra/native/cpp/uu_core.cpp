// Ultra native core (C++ backend).
//
// A flat C ABI, dlopen'd by ultra/native/__init__.py through ctypes. No Python
// headers are needed to build this, and no third-party libraries: the C++
// backend must compile on any host with a C++17 compiler, because it is the
// backend that exists when Rust does not.
//
// The Rust backend exposes the same symbols; see ../rust/src/lib.rs. Both are
// parity-tested against the pure-Python reference in ../_ref.py, so a caller may
// switch backends without changing behaviour.
//
// Only byte-level primitives live here. Nothing in this file knows about paths,
// permissions or policy: containment is decided in Python before a buffer is
// handed over.
//
// A canonical JSON writer used to live here too, and was measured out: it has to
// be fed a struct per node through ctypes, which costs 16x more than
// json.dumps() does for the same payload (6.07 ms vs 0.365 ms on a 20 KB body).
// Keeping a slower path because it is "native" would be a regression dressed up
// as an optimisation. The same reasoning removed a sha256 here (hashlib is
// SHA-NI accelerated at 1357 MB/s).

#include <cstdlib>
#include <utility>
#include <vector>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <unordered_set>

#if defined(_WIN32)
#define UU_EXPORT extern "C" __declspec(dllexport)
#else
#define UU_EXPORT extern "C" __attribute__((visibility("default")))
#endif

namespace {

// ABI revision. Bumped whenever a symbol's contract changes, so a stale .so
// left in build/ by an earlier checkout is rejected instead of called with the
// wrong signature.
constexpr int kAbi = 1;

inline uint8_t lower(uint8_t c) {
    return (c >= 'A' && c <= 'Z') ? static_cast<uint8_t>(c + 32) : c;
}

// Literal search inside one line: does ``needle`` occur in ``hay``?
//
// ``out`` is optional (null means "only tell me whether") because the counting
// pass asks exactly that; dereferencing it unconditionally was a null write.
// An empty needle never matches: callers validate their pattern first, and
// "match at every position" would report every line as a hit.
inline bool find_literal(const uint8_t* hay, size_t hlen, const uint8_t* needle,
                         size_t nlen, bool ignore_case, size_t* out) {
    if (nlen == 0 || nlen > hlen) return false;
    const size_t last = hlen - nlen;
    auto hit = [out](size_t at) {
        if (out != nullptr) *out = at;
        return true;
    };
    if (!ignore_case) {
        for (size_t i = 0; i <= last; ++i) {
            if (hay[i] == needle[0] &&
                std::memcmp(hay + i, needle, nlen) == 0) {
                return hit(i);
            }
        }
        return false;
    }
    const uint8_t first = lower(needle[0]);
    for (size_t i = 0; i <= last; ++i) {
        if (lower(hay[i]) != first) continue;
        size_t j = 1;
        for (; j < nlen; ++j) {
            if (lower(hay[i + j]) != lower(needle[j])) break;
        }
        if (j == nlen) return hit(i);
    }
    return false;
}

}  // namespace

UU_EXPORT int uu_abi_version(void) { return kAbi; }

UU_EXPORT const char* uu_backend(void) { return "cpp"; }

// Scan a text buffer line by line, keeping lines that contain ``needle``.
//
// Returned matches are byte offsets into ``buf`` so the caller slices the
// original buffer and never re-decodes it. A span covers the line content
// without its terminator (``\n`` or ``\r\n``), so slicing it yields exactly the
// line text. ``clump`` merges matches that sit at most ``clump`` lines apart
// into one span, matching ripgrep's -A/-B context behaviour; clump 0 disables
// merging, and a merged span runs from the first hit to the last one, with the
// intermediate newlines inside it for the caller to split again.
//
// On success *out holds no+1 int64 values: count, then start/end pairs, and the
// caller releases it with uu_free. Returns 0, or -1 for bad arguments.
UU_EXPORT int uu_scan_lines(const uint8_t* buf, size_t len, const uint8_t* needle,
                            size_t nlen, int ignore_case, int invert, int clump,
                            int64_t** out, size_t* count) {
    if (out == nullptr || count == nullptr) return -1;
    *out = nullptr;
    *count = 0;
    if (buf == nullptr && len != 0) return -1;
    if ((needle == nullptr || nlen == 0) && !invert) {
        // An empty pattern would match everything; treat it as a refusal so a
        // caller cannot silently get a full-file dump.
        return -1;
    }

    // First pass: how many lines match, so the result is allocated once.
    int64_t hits = 0;
    size_t pos = 0;
    while (pos < len) {
        const size_t start = pos;
        const void* nl = std::memchr(buf + pos, '\n', len - pos);
        size_t end = nl ? static_cast<size_t>(static_cast<const uint8_t*>(nl) - buf) : len;
        size_t line_end = end;
        if (line_end > start && buf[line_end - 1] == '\r') --line_end;
        const bool found = (nlen == 0)
                               ? false
                               : find_literal(buf + start, line_end - start, needle,
                                              nlen, ignore_case != 0, nullptr);
        if (found != (invert != 0)) ++hits;
        pos = (nl ? end + 1 : len);
    }
    if (hits == 0) {
        *out = static_cast<int64_t*>(std::malloc(sizeof(int64_t)));
        if (*out == nullptr) return -1;
        (*out)[0] = 0;
        return 0;
    }

    // Second pass: emit spans, merging when two hits are within ``clump`` lines.
    int64_t* spans = static_cast<int64_t*>(std::malloc(sizeof(int64_t) * (hits * 2 + 1)));
    if (spans == nullptr) return -1;
    int64_t written = 0;
    int64_t last_line = -1;
    int64_t block_start = -1;
    int64_t block_end = -1;
    int64_t line_no = 0;
    pos = 0;
    while (pos < len) {
        const size_t start = pos;
        const void* nl = std::memchr(buf + pos, '\n', len - pos);
        size_t end = nl ? static_cast<size_t>(static_cast<const uint8_t*>(nl) - buf) : len;
        size_t line_end = end;
        if (line_end > start && buf[line_end - 1] == '\r') --line_end;
        const bool found = (nlen == 0)
                               ? false
                               : find_literal(buf + start, line_end - start, needle,
                                              nlen, ignore_case != 0, nullptr);
        if (found != (invert != 0)) {
            if (clump > 0 && block_start >= 0 && line_no - last_line <= clump) {
                // Same block: grow it to the end of this line, terminator
                // excluded, so the span always ends on line content.
                block_end = static_cast<int64_t>(line_end);
            } else {
                if (block_start >= 0) {
                    spans[1 + written * 2] = block_start;
                    spans[2 + written * 2] = block_end;
                    ++written;
                }
                block_start = static_cast<int64_t>(start);
                block_end = static_cast<int64_t>(line_end);
            }
            last_line = line_no;
        }
        ++line_no;
        pos = (nl ? end + 1 : len);
    }
    if (block_start >= 0) {
        spans[1 + written * 2] = block_start;
        spans[2 + written * 2] = block_end;
        ++written;
    }
    spans[0] = written;
    *out = spans;
    *count = static_cast<size_t>(written);
    return 0;
}

// Free any buffer this library returned. One entry point, so a caller never has
// to remember which allocator produced a pointer.
UU_EXPORT void uu_free(void* ptr) { std::free(ptr); }

// Keep the first occurrence of each distinct line, preserving order.
//
// The Python reference is a list scan, quadratic on a file with tens of
// thousands of repeated lines; here it is a hash set over the same spans.
UU_EXPORT int uu_unique_lines(const uint8_t* buf, size_t len, int ign_case,
                              int64_t** out, size_t* count) {
    if (out == nullptr || count == nullptr) return -1;
    *out = nullptr;
    *count = 0;
    if (buf == nullptr && len != 0) return -1;

    std::unordered_set<std::string> seen;
    std::vector<std::pair<int64_t, int64_t>> spans;
    size_t pos = 0;
    // ``pos < len``, not ``<=``: an empty buffer has no lines, matching
    // str.splitlines(), and a trailing newline must not invent a last line.
    while (pos < len) {
        const size_t start = pos;
        const void* nl = std::memchr(buf + pos, '\n', len - pos);
        const size_t end = nl ? static_cast<size_t>(static_cast<const uint8_t*>(nl) - buf) : len;
        size_t line_end = end;
        if (line_end > start && buf[line_end - 1] == '\r') --line_end;
        std::string probe(reinterpret_cast<const char*>(buf + start), line_end - start);
        if (ign_case != 0) {
            for (char& ch : probe) {
                if (ch >= 'A' && ch <= 'Z') ch = static_cast<char>(ch + 32);
            }
        }
        if (seen.insert(std::move(probe)).second) {
            // Content span, terminator excluded, like uu_scan_lines.
            spans.emplace_back(static_cast<int64_t>(start), static_cast<int64_t>(line_end));
        }
        if (!nl) break;
        pos = end + 1;
    }
    int64_t* rows =
        static_cast<int64_t*>(std::malloc(sizeof(int64_t) * (spans.size() * 2 + 1)));
    if (rows == nullptr) return -1;
    rows[0] = static_cast<int64_t>(spans.size());
    for (size_t i = 0; i < spans.size(); ++i) {
        rows[1 + i * 2] = spans[i].first;
        rows[2 + i * 2] = spans[i].second;
    }
    *out = rows;
    *count = spans.size();
    return 0;
}
