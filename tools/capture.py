#!/usr/bin/env python3
"""
Capture CSV from the HMMD mmWave Doppler logger firmware.

The firmware streams lines like:

    #SCHEMA dev=hmmd mode=debug dop=20 rng=16 ts=us cells=f32
    #LABEL 1234567 3
    #STAT ok=812 emit=812 sync=4 bytes=1046144 retry=1 up=91500ms
    1234567,812,3,1.02e-07,3.33e-07,...,8.91e-08

This script:
  * parses the #SCHEMA line to build a proper column header
  * adds an absolute `epoch_us` column (host wall clock anchored to the
    firmware's boot-relative timer) so you can correlate with real events
  * writes a clean header + data CSV (comments are not written to the CSV)
  * relays single-keystroke labels (c/h/n/b/o/0) to the ESP32 while recording

Usage:
    python3 capture.py --port /dev/ttyUSB0 --out captures/cat_session.csv
    python3 capture.py --port COM5 --reset --interactive
    python3 capture.py --port /dev/ttyUSB0 --raw-dump probe.txt   # format probe
"""

import argparse
import csv
import os
import re
import select
import sys
import time
from collections import Counter

try:
    import serial
except ImportError:
    sys.exit("pyserial is required:  pip install pyserial")


# -------------------------------------------------------------------------- #
# terminal helpers (single-keypress labels without pressing Enter)
# -------------------------------------------------------------------------- #

IS_WINDOWS = os.name == "nt"


class Cbreak:
    """Put stdin into cbreak mode, restoring the original settings on exit.

    On Windows nothing is needed: msvcrt reads single keys without Enter.
    """

    def __init__(self, enabled):
        self.enabled = enabled and sys.stdin.isatty()
        self.saved = None

    def __enter__(self):
        if self.enabled and not IS_WINDOWS:
            import termios
            import tty
            self.saved = termios.tcgetattr(sys.stdin.fileno())
            tty.setcbreak(sys.stdin.fileno())
        return self

    def __exit__(self, *exc):
        if self.saved is not None:
            import termios
            termios.tcsetattr(sys.stdin.fileno(), termios.TCSADRAIN, self.saved)
        return False


def read_key(timeout):
    if not sys.stdin.isatty():
        return None

    if IS_WINDOWS:
        import msvcrt
        deadline = time.time() + timeout
        while not msvcrt.kbhit():
            if time.time() >= deadline:
                return None
            time.sleep(0.005)
        ch = msvcrt.getwch()
        if ch in ("\x00", "\xe0"):      # arrow/function keys send two codes; ignore them
            msvcrt.getwch()
            return None
        if ch == "\x03":                # Ctrl+C
            raise KeyboardInterrupt
        return ch.lower()               # works with Caps Lock on, too

    # Read the fd directly instead of sys.stdin.read(). sys.stdin is buffered,
    # so a single read() there can pull several bytes off the tty into Python's
    # internal buffer, where select() -- which only watches the kernel fd --
    # cannot see them. Typing two keys faster than the poll interval would then
    # silently lose the second one and desync your labels from the data.
    fd = sys.stdin.fileno()
    r, _, _ = select.select([fd], [], [], timeout)
    if not r:
        return None
    try:
        data = os.read(fd, 1)
    except OSError:
        return None
    if not data:
        return None
    return data.decode("utf-8", "replace").lower()


# --------------------------------------------------------------------------- #
# schema -> column names
# --------------------------------------------------------------------------- #

SCHEMA_RE = re.compile(r"^#SCHEMA\s+(.*)$")


def parse_schema(line):
    m = SCHEMA_RE.match(line)
    if not m:
        return None
    return dict(kv.split("=", 1) for kv in m.group(1).split() if "=" in kv)


DOP_BINS = 20
RNG_GATES = 16


def _debug_names(dop, rng):
    return (["ts_us", "frame", "label"]
            + [f"d{d}g{g}" for d in range(dop) for g in range(rng)])


def _report_names(gates):
    return (["ts_us", "frame", "label", "presence", "dist_cm"]
            + [f"e{g:02d}" for g in range(gates)])


def columns_for(schema, nfields):
    """Return a column-name list matching the firmware's data row order."""
    mode = (schema or {}).get("mode")

    if mode == "debug":
        names = _debug_names(int(schema.get("dop", DOP_BINS)),
                             int(schema.get("rng", RNG_GATES)))
    elif mode == "report":
        names = _report_names(int(schema.get("gates", RNG_GATES)))
    elif nfields == 3 + DOP_BINS * RNG_GATES:
        # No #SCHEMA line: the capture was attached after the firmware had already
        # booted. The field count alone identifies the mode, because the geometry
        # of this sensor is fixed.
        names = _debug_names(DOP_BINS, RNG_GATES)
    elif nfields == 5 + RNG_GATES:
        names = _report_names(RNG_GATES)
    else:
        names = (["ts_us", "frame", "label"]
                 + [f"c{i:03d}" for i in range(max(0, nfields - 3))])

    if len(names) != nfields:
        # Tolerate a mismatch rather than crashing a long capture.
        if len(names) < nfields:
            names += [f"extra{i:03d}" for i in range(nfields - len(names))]
        else:
            names = names[:nfields]

    return names


def expected_fields(schema):
    """Number of comma-separated fields a data row must have, or None if unknown."""
    mode = (schema or {}).get("mode")
    if mode == "debug":
        return 3 + int(schema.get("dop", 20)) * int(schema.get("rng", 16))
    if mode == "report":
        return 5 + int(schema.get("gates", 16))
    return None


def with_epoch(names):
    return names[:1] + ["epoch_us"] + names[1:]


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #

def main():
    ap = argparse.ArgumentParser(description="Capture HMMD RDMAP/report CSV")
    ap.add_argument("--port", required=True, help="serial port, e.g. /dev/ttyUSB0 or COM5")
    ap.add_argument("--baud", type=int, default=921600, help="log-link baud (default 921600)")
    ap.add_argument("--out", help="output CSV path (default captures/hmmd_<ts>.csv)")
    ap.add_argument("--duration", type=float, default=0.0, help="stop after N seconds (0 = forever)")
    ap.add_argument("--max-frames", type=int, default=0, help="stop after N data rows (0 = no limit)")
    ap.add_argument("--settle", type=float, default=1.0, help="seconds to discard after opening")
    ap.add_argument("--reset", action="store_true", help="pulse EN/RTS to reset the ESP32 first")
    ap.add_argument("--interactive", action="store_true", help="relay keystrokes as label commands")
    ap.add_argument("--raw-dump", help="also write every raw serial line (verbatim) to this file")
    ap.add_argument("--no-epoch", action="store_true", help="omit the epoch_us column")
    ap.add_argument("--quiet", action="store_true", help="suppress comment echo on stderr")
    args = ap.parse_args()

    # ---- output paths -----------------------------------------------------
    if args.out:
        out_path = args.out
    else:
        stamp = time.strftime("%Y%m%d-%H%M%S")
        out_path = os.path.join("captures", f"hmmd_{stamp}.csv")
    os.makedirs(os.path.dirname(os.path.abspath(out_path)) or ".", exist_ok=True)

    # ---- open serial ------------------------------------------------------
    try:
        ser = serial.Serial()
        ser.port = args.port
        ser.baudrate = args.baud
        ser.timeout = 0.05
        ser.write_timeout = 1.0
        ser.open()
    except Exception as exc:
        sys.exit(f"cannot open {args.port}: {exc}")

    if args.reset:
        # esptool-style reset into run mode: EN low, IO0 high, then release.
        try:
            ser.setDTR(False)
            ser.setRTS(True)
            time.sleep(0.12)
            ser.setRTS(False)
        except Exception:
            pass
    else:
        try:
            ser.setDTR(False)
            ser.setRTS(False)
        except Exception:
            pass

    if args.settle > 0:
        time.sleep(args.settle)
    ser.reset_input_buffer()
    # Ask the firmware to re-print its #SCHEMA line, so columns are known even
    # when we attach to a board that is already running (no --reset).
    try:
        ser.write(b"?")
        ser.flush()
    except Exception:
        pass

    rawf = None
    if args.raw_dump:
        os.makedirs(os.path.dirname(os.path.abspath(args.raw_dump)) or ".", exist_ok=True)
        rawf = open(args.raw_dump, "w", encoding="utf-8", errors="replace")

    csvf = None
    writer = None
    schema = None
    schema_mode = None
    names = None
    nfields = None
    rollover_pending = False
    file_index = 0
    epoch_anchor = None      # epoch_us = epoch_anchor + ts_us
    prev_ts = None
    pending = b""            # partial line left over when readline() times out mid-row
    bad_rows = 0             # rows dropped because their field count was wrong
    written_paths = []

    rows = 0
    started = time.time()
    label_hist = Counter()
    stats = {}
    comment_echo = not args.quiet

    def log(msg):
        if comment_echo:
            print(msg, file=sys.stderr)

    def open_writer(fields):
        """Open a CSV for this field layout, rolling to a new file if one is open."""
        nonlocal csvf, writer, names, nfields, file_index
        nfields = len(fields)
        names = list(fields) if args.no_epoch else with_epoch(fields)

        if csvf is not None:
            csvf.close()
            file_index += 1
            root, ext = os.path.splitext(out_path)
            path = f"{root}_{file_index}{ext}"
        else:
            path = out_path

        csvf = open(path, "w", newline="", encoding="utf-8")
        written_paths.append(path)
        writer = csv.writer(csvf)
        writer.writerow(names)
        log(f"[csv] {path}  ({len(names)} columns)")

    def handle_comment(line):
        nonlocal schema, schema_mode, rollover_pending
        if line.startswith("#SCHEMA"):
            s = parse_schema(line)
            m = (s or {}).get("mode")
            if schema_mode is not None and m != schema_mode and csvf is not None:
                log(f"[warn] firmware mode changed {schema_mode} -> {m}; "
                    f"rolling to a new file")
                rollover_pending = True
            schema = s
            schema_mode = m
            log(f"[schema] {schema}")
        elif line.startswith("#STAT"):
            for kv in line[5:].split():
                if "=" in kv:
                    k, v = kv.split("=", 1)
                    stats[k] = v
            if comment_echo:
                log(f"[stat] {line[5:]}")
        else:
            log(f"[fw] {line}")

    def send(cmd):
        try:
            ser.write(cmd.encode())
            ser.flush()
        except Exception as exc:
            log(f"[warn] write failed: {exc}")

    # ---- read loop --------------------------------------------------------
    interrupted = False
    try:
        with Cbreak(args.interactive):
            while True:
                if args.duration and (time.time() - started) >= args.duration:
                    break
                if args.max_frames and rows >= args.max_frames:
                    break

                key = read_key(0.0) if args.interactive else None
                if key:
                    if key in "chbn o0".replace(" ", ""):
                        send(key)
                        log(f"[label] -> '{key}'")
                    elif key == "q":
                        break
                    elif key in "123456789":
                        send(key)
                        log(f"[stride] -> {key}")
                    elif key == "p":
                        send(key)
                        log("[pause] toggled")
                    elif key == "?":
                        log("[keys] d=debug r=report x=raw c=cat h=human "
                            "n=empty b=both o=other 0=clear 1-9=stride p=pause q=quit")

                raw = ser.readline()
                if not raw:
                    continue

                # readline() returns a partial line when its timeout expires in
                # the middle of a (long) debug row. Keep the piece and wait for
                # the rest instead of treating it as a row of its own.
                if not raw.endswith(b"\n"):
                    pending += raw
                    if len(pending) > 65536:      # garbage with no newline; drop it
                        pending = b""
                    continue
                raw = pending + raw
                pending = b""

                if rawf:
                    rawf.write(f"{time.time_ns()//1000}\t")
                    rawf.write(raw.decode("utf-8", "replace").rstrip("\r\n"))
                    rawf.write("\n")

                line = raw.decode("utf-8", "replace").strip()
                if not line:
                    continue
                if line.startswith("#"):
                    handle_comment(line)
                    continue

                fields = line.split(",")
                if len(fields) < 3:
                    continue

                # Wait briefly for the #SCHEMA line so the CSV gets real column names.
                if schema is None and writer is None and time.time() - started < 3.0:
                    continue

                # A row with the wrong number of fields is corrupted (e.g. the
                # first, cut-off line after opening the port). Drop it -- never
                # start a new file because of it. New files only on mode change.
                expected = expected_fields(schema) or nfields
                if expected is not None and len(fields) != expected:
                    bad_rows += 1
                    if bad_rows <= 5 or bad_rows % 100 == 0:
                        log(f"[warn] dropped malformed row ({len(fields)} fields, "
                            f"expected {expected}); total dropped={bad_rows}")
                    continue

                if writer is None or rollover_pending:
                    if schema is None:
                        log("[warn] no #SCHEMA line seen (capture attached after the board "
                            "had already booted). Inferring the layout from the field "
                            "count; column names will still be correct. To guarantee "
                            "a schema line, use --reset or press 'd' right after "
                            "connecting.")
                    open_writer(columns_for(schema, len(fields)))
                    rollover_pending = False
                    epoch_anchor = None
                    prev_ts = None

                if args.no_epoch:
                    out = fields
                else:
                    try:
                        ts = int(fields[0])
                    except ValueError:
                        continue
                    if epoch_anchor is None or (prev_ts is not None and ts < prev_ts - 1_000_000):
                        epoch_anchor = time.time_ns() // 1000 - ts
                    prev_ts = ts
                    out = [fields[0], str(epoch_anchor + ts)] + fields[1:]

                writer.writerow(out)
                rows += 1

                try:
                    label_hist[int(fields[2])] += 1
                except (ValueError, IndexError):
                    pass

                if rows % 200 == 0:
                    csvf.flush()

    except KeyboardInterrupt:
        interrupted = True
    finally:
        try:
            ser.reset_input_buffer()
        except Exception:
            pass
        ser.close()
        if csvf:
            csvf.close()
        if rawf:
            rawf.close()

    # ---- summary ----------------------------------------------------------
    elapsed = time.time() - started
    print()
    print(f"wrote {rows} rows to " + (", ".join(written_paths) or out_path))
    if len(written_paths) > 1:
        print("  (more than one file: the firmware mode changed during the capture)")
    if bad_rows:
        print(f"dropped {bad_rows} malformed rows")
    if elapsed > 0:
        print(f"elapsed {elapsed:.1f}s  ->  {rows/elapsed:.2f} rows/s")
    if stats:
        print("firmware stats: " + " ".join(f"{k}={v}" for k, v in stats.items()))
    if label_hist:
        legend = {0: "unlabeled", 1: "empty", 2: "human", 3: "cat", 4: "human+cat", 5: "other"}
        print("label counts: " + ", ".join(
            f"{legend.get(k, k)}={v}" for k, v in sorted(label_hist.items())))
    if interrupted:
        print("(interrupted)")


if __name__ == "__main__":
    main()
