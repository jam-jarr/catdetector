#!/usr/bin/env python3
"""
Offline self-test for capture.py. No hardware, no pyserial required.

A fake `serial` module is injected before importing capture, then synthetic
firmware streams are pushed through main() and the resulting CSV files are
checked. This exercises the real parsing, header construction, epoch anchoring
and rollover logic.

    python3 tools/test_capture.py
"""

import csv
import os
import select
import sys
import tempfile
import types

# ---- inject a stub pyserial BEFORE importing capture ----------------------
_stub = types.ModuleType("serial")


class _FakeSerial:
    QUEUE = []

    def __init__(self):
        self.port = None
        self.baudrate = None
        self.timeout = None
        self.write_timeout = None

    def open(self):
        pass

    def close(self):
        pass

    def setDTR(self, v):
        pass

    def setRTS(self, v):
        pass

    def reset_input_buffer(self):
        pass

    def write(self, b):
        pass

    def flush(self):
        pass

    def readline(self):
        return _FakeSerial.QUEUE.pop(0) if _FakeSerial.QUEUE else b""


_stub.Serial = _FakeSerial
sys.modules.setdefault("serial", _stub)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import capture  # noqa: E402


def dbg_row(ts, frame, label, ncell=320):
    cells = [f"{1.0e-7 * (i + 1):.4g}" for i in range(ncell)]
    return ",".join([str(ts), str(frame), str(label)] + cells).encode()


def rep_row(ts, frame, label, gates=16):
    return ",".join([str(ts), str(frame), str(label), "1", "284"] +
                    [str(i * 100) for i in range(gates)]).encode()


def run(stream, out, extra=()):
    _FakeSerial.QUEUE = [line + b"\n" for line in stream]
    n_data = sum(1 for line in stream if not line.startswith(b"#"))
    sys.argv = ["capture.py", "--port", "FAKE", "--out", out, "--settle", "0",
                "--quiet", "--max-frames", str(n_data)] + list(extra)
    capture.main()


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.reader(fh))


def main():
    tmp = tempfile.mkdtemp(prefix="hmmd-test-")
    ok = 0

    # --- 1. debug mode ----------------------------------------------------
    stream = [b"#SCHEMA dev=hmmd mode=debug dop=20 rng=16 ts=us cells=f32",
              b"#LABEL 1000 3"]
    stream += [dbg_row(1000 + i * 110000, i + 1, 3) for i in range(5)]
    run(stream, os.path.join(tmp, "debug.csv"))
    rows = read_csv(os.path.join(tmp, "debug.csv"))
    assert len(rows) - 1 == 5, f"expected 5 data rows, got {len(rows) - 1}"
    assert len(rows[0]) == 324, f"expected 324 columns, got {len(rows[0])}"
    assert rows[0][:5] == ["ts_us", "epoch_us", "frame", "label", "d0g0"], rows[0][:5]
    assert rows[0][-1] == "d19g15", rows[0][-1]
    epochs = [int(r[1]) for r in rows[1:]]
    assert epochs == sorted(epochs), "epoch_us not monotonic"
    offsets = {int(r[1]) - int(r[0]) for r in rows[1:]}
    assert len(offsets) == 1, f"epoch anchor drifted across rows: {offsets}"
    print("  1. debug mode: 324 cols, epoch anchored, 5 rows  OK")
    ok += 1

    # --- 2. report mode ---------------------------------------------------
    stream = [b"#SCHEMA dev=hmmd mode=report gates=16 ts=us cells=u16"]
    stream += [rep_row(5000 + i * 100000, i + 1, 2) for i in range(4)]
    run(stream, os.path.join(tmp, "report.csv"))
    rows = read_csv(os.path.join(tmp, "report.csv"))
    assert len(rows[0]) == 22, len(rows[0])
    assert rows[0][2:6] == ["frame", "label", "presence", "dist_cm"], rows[0][2:6]
    assert rows[0][-1] == "e15", rows[0][-1]
    assert len(rows) - 1 == 4
    print("  2. report mode: 22 cols, presence/dist  OK")
    ok += 1

    # --- 3. mode change mid-stream must roll to a new file ----------------
    stream = [b"#SCHEMA dev=hmmd mode=debug dop=20 rng=16 ts=us cells=f32"]
    stream += [dbg_row(1000 + i * 100000, i + 1, 3) for i in range(3)]
    stream += [b"#SCHEMA dev=hmmd mode=report gates=16 ts=us cells=u16"]
    stream += [rep_row(9000 + i * 100000, i + 4, 2) for i in range(3)]
    run(stream, os.path.join(tmp, "mix.csv"))
    assert os.path.exists(os.path.join(tmp, "mix.csv"))
    assert os.path.exists(os.path.join(tmp, "mix_1.csv"))
    a = read_csv(os.path.join(tmp, "mix.csv"))
    b = read_csv(os.path.join(tmp, "mix_1.csv"))
    assert len(a) - 1 == 3 and len(a[0]) == 324, (len(a), len(a[0]))
    assert len(b) - 1 == 3 and len(b[0]) == 22, (len(b), len(b[0]))
    print("  3. mode change: rolled to mix_1.csv, no corruption  OK")
    ok += 1

    # --- 4. timestamp reset (ESP32 reboot) re-anchors epoch ---------------
    # Without re-anchoring, the post-reboot rows would land ~50 s in the past
    # (epoch computed with the stale anchor). The synthetic stream runs in a
    # few hundred microseconds of real host time, so the check is that there
    # is no large discontinuity -- not that values strictly increase.
    stream = [b"#SCHEMA dev=hmmd mode=debug dop=20 rng=16 ts=us cells=f32"]
    stream += [dbg_row(50_000_000 + i * 100000, i + 1, 3) for i in range(3)]
    stream += [dbg_row(10_000 + i * 100000, i + 4, 3) for i in range(3)]  # reboot
    run(stream, os.path.join(tmp, "reboot.csv"))
    rows = read_csv(os.path.join(tmp, "reboot.csv"))
    epochs = [int(r[1]) for r in rows[1:]]
    spread = max(epochs) - min(epochs)
    assert spread < 5_000_000, f"epoch jumped {spread/1e6:.1f}s across reboot"
    print("  4. ts reset: epoch re-anchored, no 50 s discontinuity  OK")
    ok += 1

    # --- 5. keystroke relay must not drop fast keypresses -----------------
    # A buffered read on sys.stdin can swallow several tty bytes into Python's
    # buffer, where select() -- which watches only the kernel fd -- cannot see
    # them. This reproduces that failure and then checks read_key() avoids it.
    if not capture.IS_WINDOWS:
        import pty
        import tty

        master, slave = pty.openpty()
        tty.setcbreak(slave)                      # same mode Cbreak() applies
        buffered = os.fdopen(os.dup(slave), "r", errors="replace")

        os.write(master, b"cn")
        r, _, _ = select.select([slave], [], [], 0.5)
        got_old = buffered.read(1) if r else None
        r, _, _ = select.select([slave], [], [], 0.2)
        got_old_2 = buffered.read(1) if r else None
        buffered.close()
        assert (got_old, got_old_2) == ("c", None), (
            "expected the old buffered approach to lose the second key, "
            f"got {(got_old, got_old_2)!r}")

        class _Shim:
            def __init__(self, fd):
                self._fd = fd

            def isatty(self):
                return True

            def fileno(self):
                return self._fd

        os.write(master, b"hn")
        saved_stdin = sys.stdin
        sys.stdin = _Shim(slave)
        try:
            new_keys = (capture.read_key(0.5), capture.read_key(0.5))
        finally:
            sys.stdin = saved_stdin
            os.close(master)
            os.close(slave)

        assert new_keys == ("h", "n"), f"lost a keystroke: {new_keys!r}"
        print("  5. keystroke relay: both keys delivered (old path lost one)  OK")
        ok += 1
    else:
        print("  5. keystroke relay: skipped (Windows path)")

    total = 5
    print(f"\n{ok}/{total} tests passed  ({tmp})")


if __name__ == "__main__":
    main()
