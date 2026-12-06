"""Parity tests for the native cores against the pure-Python reference.

Every native answer is compared with ``ultra/native/_ref.py``, never with the
other backend: two implementations agreeing on a shared bug is exactly what a
reference is there to catch. The suite runs with whatever backends are built,
and skips the native half when none is, so a checkout without a compiler still
gets a green run and the Python path is still covered.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from ultra import native
from ultra.native import _ref


HAVE_NATIVE = native.status()["backend"] != "python"


def _bodies() -> list[bytes]:
    """Inputs that exercise the edges both cores must agree on."""
    return [
        b"",
        b"a",
        b"a\n",
        b"a\nb",
        b"a\r\nb\r\n",
        b"a\r\nb\n",
        b"\n\n\n",
        b"alpha\nbeta\nALPHA\ngamma\nalpha\n",
        b"one\r\ntwo\r\nONE\r\n",
        "ünïcode\nπ\nünïcode\n".encode(),
        b"x" * 5000 + b"\n" + b"x" * 5000 + b"\n" + b"y\n",
        b"tab\there\nno tab\n",
        b"trailing spaces   \ntrailing spaces   \n",
        b"\xff\xfe binary\n\xff\xfe binary\n",
    ]


class TestReference(unittest.TestCase):
    """The reference itself, so a parity pass means something."""

    def test_spans_slice_to_the_lines(self):
        for body in _bodies():
            spans = _ref.line_spans(body)
            self.assertEqual(len(spans), len(body.splitlines()))
            for start, end in spans:
                self.assertNotIn(b"\n", body[start:end])
                self.assertFalse(body[start:end].endswith(b"\r"))

    def test_empty_buffer_has_no_lines(self):
        self.assertEqual(_ref.line_spans(b""), [])
        self.assertEqual(_ref.scan_lines(b"", b"a"), [])

    def test_scan_limit_caps_spans_but_not_the_last_block(self):
        body = b"a\nb\na\nc\na\n"
        self.assertEqual(_ref.scan_lines(body, b"a", limit=1), [(0, 1)])
        # With clump, the last returned block may still grow: dropping the
        # later hit would remove context the merge promised.
        self.assertEqual(
            _ref.scan_lines(body, b"a", clump=2, limit=1),
            [(0, 9)],
        )

    def test_scan_clump_measures_from_the_previous_hit(self):
        body = b"a\nb\nc\nd\ne"
        spans = _ref.scan_lines(body, b"a", clump=1)
        self.assertEqual(spans, [(0, 1)])
        spans = _ref.scan_lines(b"a\nb\nc", b"c", clump=5)
        self.assertEqual(spans, [(4, 5)])

    def test_scan_refuses_an_empty_needle(self):
        with self.assertRaises(ValueError):
            _ref.scan_lines(b"a\n", b"")


@unittest.skipUnless(HAVE_NATIVE, "no native backend is built")
class TestParity(unittest.TestCase):
    """Native answers must equal the reference, byte for byte."""

    def test_grep_matches_the_reference(self):
        for body in _bodies():
            with self.subTest(body=body[:24]):
                text = body.decode("utf-8", "surrogateescape")
                for needle in ("a", "x", "ünïcode", "\t"):
                    got = native.grep_matches(text, needle)
                    if got is None:
                        # Declining is only allowed for what the wrapper
                        # documents: an empty needle or a non-ASCII buffer with
                        # case folding. Anything else is a real regression.
                        self.assertFalse(needle)
                        continue
                    spans = _ref.scan_lines(body, needle.encode())
                    want = [
                        (number, body[start:end].decode("utf-8", "surrogateescape"))
                        for number, (start, end) in enumerate(_ref.line_spans(body), 1)
                        if (start, end) in spans
                    ]
                    self.assertEqual(got, want)

    def test_invert_and_clump_match_the_reference(self):
        body = b"a\nb\na\nc\nd\na\n"
        text = body.decode()
        for invert in (False, True):
            for clump in (0, 1, 2, 5):
                with self.subTest(invert=invert, clump=clump):
                    got = native.grep_lines(text, "a", invert=invert, clump=clump)
                    spans = _ref.scan_lines(body, b"a", invert=invert, clump=clump)
                    self.assertEqual(
                        got, b"\n".join(body[s:e] for s, e in spans).decode()
                    )

    def test_empty_pattern_is_never_answered_natively(self):
        self.assertIsNone(native.grep_lines("a\nb\n", ""))
        self.assertIsNone(native.grep_matches("a\nb\n", ""))

    def test_grep_limit_returns_the_same_prefix_as_the_reference(self):
        body = b"""alpha
beta
alpha
gamma
alpha
alpha
"""
        text = body.decode()
        for limit in (1, 2, 10):
            with self.subTest(limit=limit):
                got = native.grep_matches(text, "alpha", limit=limit)
                spans = _ref.scan_lines(body, b"alpha", limit=limit)
                want = [
                    (number, body[start:end].decode())
                    for number, (start, end) in enumerate(_ref.line_spans(body), 1)
                    if (start, end) in spans
                ]
                self.assertEqual(got, want)
                self.assertLessEqual(len(got or []), limit)


class TestFallback(unittest.TestCase):
    """Without a backend the wrappers must decline, not guess."""

    def test_python_backend_declines_every_native_call(self):
        from unittest import mock

        with mock.patch.object(native, "_lib", return_value=None):
            self.assertIsNone(native.grep_matches("a\nb\n", "a"))
            self.assertIsNone(native.grep_lines("a\nb\n", "a"))

    def test_literal_detection(self):
        for pattern in ("alpha", "a b", "x_y_z", "a-b", "ünïcode", "100%"):
            self.assertTrue(native.is_literal(pattern), pattern)
        for pattern in ("a.b", "a|b", "a*", "a\\d", "[abc]", "^a$", "", "a\tb"):
            self.assertFalse(native.is_literal(pattern), pattern)


@unittest.skipUnless(HAVE_NATIVE, "no native backend is built")
class TestTools(unittest.IsolatedAsyncioTestCase):
    """The harness paths that use the native core still behave."""

    def setUp(self):
        import ultra.bootstrap  # noqa: F401 - registers every tool
        from ultra.core import EventLog
        from ultra.ports import ToolContext

        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.ws = Path(self.dir.name)
        self.ctx = ToolContext(
            workspace=self.ws, log=EventLog(self.ws / ".ultra" / "e.db"), session="t"
        )

    async def test_files_search_finds_literal_and_regex(self):
        from ultra.ports import handler_of

        (self.ws / "a.py").write_text("import os\nprint('hi')\n", encoding="utf-8")
        (self.ws / "b.md").write_text("# hi there\n", encoding="utf-8")
        for pattern in ("hi", "h."):
            out = await handler_of("files.search")({"pattern": pattern}, self.ctx)
            self.assertTrue(out.ok, out.summary)
            self.assertIn("a.py:2:", out.summary)
            self.assertIn("b.md:1:", out.summary)

    async def test_files_search_honours_limit_and_marks_truncation(self):
        from ultra.ports import handler_of

        body = "\n".join(f"hit {index}" for index in range(1000))
        (self.ws / "many.txt").write_text(body, encoding="utf-8")
        out = await handler_of("files.search")({"pattern": "hit", "limit": 3}, self.ctx)
        self.assertTrue(out.ok, out.summary)
        self.assertEqual(len(out.data["matches"]), 3)
        self.assertTrue(out.data["truncated"])

    async def test_text_ops_unique_uses_dict_order(self):
        from ultra.ports import handler_of

        body = "b\na\nb\n\nc\na\n\n"
        (self.ws / "d.txt").write_text(body, encoding="utf-8")
        out = await handler_of("text.ops")(
            {"path": "d.txt", "ops": ["unique"]}, self.ctx
        )
        self.assertTrue(out.ok, out.summary)
        self.assertEqual(
            out.summary, "\n".join(dict.fromkeys(body.splitlines())) + "\n"
        )

    async def test_status_reports_the_backend(self):
        from ultra.ports import handler_of

        out = await handler_of("native.status")({}, self.ctx)
        self.assertTrue(out.ok, out.summary)
        self.assertIn(out.data["backend"], ("rust", "cpp"))
        self.assertEqual(out.data["abi"], native.ABI)

    async def test_bench_compares_native_output_with_python_output(self):
        from unittest import mock

        from ultra import tools_native
        from ultra.ports import handler_of

        with mock.patch.object(tools_native, "BENCH_LINES", 200):
            out = await handler_of("native.bench")({}, self.ctx)
        self.assertTrue(out.ok, out.summary)
        self.assertIn("grep (sparse): python", out.summary)


class TestVerifyMode(unittest.TestCase):
    """ULTRA_NATIVE_VERIFY re-derives every answer; a mismatch must fall back."""

    def test_a_lying_library_falls_back_instead_of_answering(self):
        if not HAVE_NATIVE:
            self.skipTest("no native backend is built")
        from unittest import mock

        with mock.patch.object(native, "VERIFY", True), mock.patch.object(
            native, "_scan_spans", return_value=[(0, 0)]
        ):
            self.assertIsNone(native.grep_matches("a\nb\n", "b"))


if __name__ == "__main__":
    unittest.main()
