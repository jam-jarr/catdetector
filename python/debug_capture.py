"""
Debug-mode capture & analysis for the Waveshare HMMD mmWave sensor (S3KM1110).

The ESP32 must run debugmode_test/debugmode_test.ino (a USB <-> radar bridge).
Close the Arduino Serial Monitor before running this script.

Debug mode (from the Waveshare wiki):
    AA BF 10 14 | RDMAP: 20 (Doppler) x 16 (range gates) x 4 bytes | FD FC FB FA
The exact byte layout is only partly documented, so this script records the raw
bytes and reports what it actually finds (frame length, frame rate, data type).

Usage (from the project folder):
    python python/debug_capture.py --list-ports
    python python/debug_capture.py --port COM3 --seconds 10 --name human_walk
    python python/debug_capture.py --port COM3 --seconds 10 --name cat_walk --show
    python python/debug_capture.py --analyze data/debug/hand_01.bin --show
    python python/debug_capture.py --analyze "data/debug/*.bin"     # re-decode all

NAMING RULE (for the classifier): the first word of --name is the class label:
    human_..., cat_..., empty_..., both_...      (one scenario per recording!)

Outputs (in data/debug/):
    <name>_NN.bin   raw bytes from the sensor
    <name>_NN.json  capture info (port, mode, duration)
    <name>_NN.npy   decoded maps, shape (frames, 20 Doppler, 16 gates)
    <name>_NN.png   plots: average range-Doppler map, range-time, Doppler-time
"""

import argparse
import json
import struct
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

USB_BAUD = 921600           # must match USB_BAUD in debugmode_test.ino
N_GATES = 16                # range gates, 0.7 m each
N_DOPPLER = 20              # Doppler (velocity) bins
GATE_M = 0.7

CMD_HEAD = bytes.fromhex("FDFCFBFA")
CMD_TAIL = bytes.fromhex("04030201")
MODES = {"debug": 0x00, "report": 0x04, "normal": 0x64}

DEBUG_HEAD = bytes.fromhex("AABF1014")
DEBUG_TAIL = bytes.fromhex("FDFCFBFA")
REPORT_HEAD = bytes.fromhex("F4F3F2F1")

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "debug"
KNOWN_LABELS = {"human", "cat", "empty", "both"}


# ---------------------------------------------------------------- commands
def mode_command(mode: str) -> bytes:
    """Set-mode command 0x0012: FD FC FB FA | 08 00 | 12 00 | 00 00 | value (4B) | 04 03 02 01"""
    return CMD_HEAD + struct.pack("<HHHI", 8, 0x0012, 0, MODES[mode]) + CMD_TAIL


def hexdump(data: bytes, limit: int = 96, per_line: int = 16) -> str:
    chunk = data[:limit]
    lines = [chunk[i:i + per_line].hex(" ").upper() for i in range(0, len(chunk), per_line)]
    more = f"\n  ... ({len(data) - limit} more bytes)" if len(data) > limit else ""
    return "\n".join("  " + line for line in lines) + more


def find_all(data: bytes, pattern: bytes) -> list:
    out, i = [], data.find(pattern)
    while i != -1:
        out.append(i)
        i = data.find(pattern, i + 1)
    return out


# ---------------------------------------------------------------- serial
def list_serial_ports():
    from serial.tools import list_ports
    ports = list(list_ports.comports())
    if not ports:
        print("No serial ports found. Is the ESP32 plugged in?")
    for p in ports:
        print(f"  {p.device:12s} {p.description}")
    return ports


def pick_port(port):
    if port:
        return port
    from serial.tools import list_ports
    usb = [p for p in list_ports.comports() if p.vid is not None]
    if len(usb) == 1:
        print(f"Using port {usb[0].device} ({usb[0].description})")
        return usb[0].device
    print("Could not pick a port automatically. Available ports:")
    list_serial_ports()
    sys.exit("Run again with --port <PORT>  (e.g. --port COM3 or --port /dev/ttyUSB0)")


def next_path(name: str) -> Path:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    i = 1
    while (DATA_DIR / f"{name}_{i:02d}.bin").exists():
        i += 1
    return DATA_DIR / f"{name}_{i:02d}.bin"


def capture(port: str, seconds: float, mode: str, name: str):
    import serial

    ser = serial.Serial()
    ser.port = port
    ser.baudrate = USB_BAUD
    ser.timeout = 0.05
    ser.dtr = False      # keep the ESP32 from resetting / entering boot mode on open
    ser.rts = False
    try:
        ser.open()
    except serial.SerialException as e:
        sys.exit(f"Could not open {port}: {e}\n"
                 "Is the Arduino Serial Monitor still open? Close it and try again.")

    time.sleep(0.5)
    ser.reset_input_buffer()

    cmd = mode_command(mode)
    ser.write(cmd)
    print(f"Sent '{mode}' mode command: {cmd.hex(' ').upper()}")
    print(f"Recording {seconds:.0f} s ... (Ctrl+C to stop early)")

    data = bytearray()
    t0 = last = time.time()
    try:
        while time.time() - t0 < seconds:
            data += ser.read(4096)
            if time.time() - last >= 1.0:
                last = time.time()
                print(f"  {last - t0:5.1f} s   {len(data):7d} bytes")
    except KeyboardInterrupt:
        print("Stopped by user.")
    duration = time.time() - t0
    ser.close()

    out = next_path(name)
    out.write_bytes(data)
    out.with_suffix(".json").write_text(json.dumps({
        "port": port, "mode": mode, "duration_s": round(duration, 3),
        "bytes": len(data), "recorded_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }, indent=2))
    print(f"Saved {len(data)} bytes to {out}")
    return bytes(data), duration, out


# ---------------------------------------------------------------- analysis
def report_acks(data: bytes):
    """ACK frames start with FD FC FB FA; the set-mode ACK has command word 12 01."""
    for i in find_all(data, CMD_HEAD):
        if data[i + 6:i + 8] == b"\x12\x01":
            status = data[i + 8:i + 10]
            ok = "OK" if status == b"\x00\x00" else f"status {status.hex(' ')}"
            print(f"Sensor acknowledged the mode command ({ok}) at byte {i}")
            return True
    return False


def diagnose_no_debug_frames(data: bytes):
    print("\nNo Debug-mode frames (AA BF 10 14) found.")
    if not data:
        print("  -> 0 bytes received. Check: debugmode_test.ino uploaded? correct port? "
              "Serial Monitor closed? wiring (TX/RX crossed)?")
        return
    if REPORT_HEAD in data:
        print("  -> Found Report-mode frames (F4 F3 F2 F1): sensor is still in REPORT mode.")
    if b"Range" in data or b"ON\r\n" in data or b"OFF" in data:
        print("  -> Found Normal-mode text (ON/OFF/Range): sensor is still in NORMAL mode.")
    print("  First bytes received:")
    print(hexdump(data, 64))


def choose_dtype(raw_u32: np.ndarray, dtype: str) -> str:
    if dtype != "auto":
        return dtype
    as_f = raw_u32.view("<f4")
    nonzero = raw_u32[raw_u32 != 0]
    if nonzero.size == 0:
        return "uint32"
    # Positive float32 values >= 1 look like integers above ~1e9 when read as uint32
    looks_float = (np.isfinite(as_f).all() and (as_f >= 0).all()
                   and np.median(nonzero) > 1e8 and as_f.max() < 1e15)
    return "float32" if looks_float else "uint32"


def analyze(data: bytes, duration=None, out_path=None, dtype="auto", plot=True, show=False):
    print(f"\n=== Analysis ===\nTotal bytes: {len(data)}")
    if duration:
        print(f"Duration: {duration:.1f} s  ->  {len(data) / duration:.0f} bytes/s "
              f"(radar UART max is ~11520 bytes/s)")
    report_acks(data)

    heads = find_all(data, DEBUG_HEAD)
    if not heads:
        diagnose_no_debug_frames(data)
        return None
    if len(heads) < 2:
        print("Only one Debug frame header found - record for longer.")
        return None

    # Bytes between consecutive headers (last, possibly incomplete frame is skipped)
    bodies = [data[a + 4:b] for a, b in zip(heads, heads[1:])]
    lengths = Counter(len(b) for b in bodies)
    body_len = lengths.most_common(1)[0][0]
    good = [b for b in bodies if len(b) == body_len]
    tails_ok = sum(b.endswith(DEBUG_TAIL) for b in good)

    print(f"Debug frame headers found: {len(heads)}")
    print(f"Bytes between headers (most common): {lengths.most_common(5)}")
    print(f"Frames with the usual length: {len(good)}, ending with tail FD FC FB FA: {tails_ok}")
    if duration:
        print(f"Frame rate: {len(heads) / duration:.2f} frames/s")
    print("First frame body (hex):")
    print(hexdump(good[0]))

    payload_len = body_len - 4 if tails_ok > len(good) // 2 else body_len
    expected = N_DOPPLER * N_GATES * 4
    print(f"\nPayload length: {payload_len} bytes  (docs expect 20 x 16 x 4 = {expected})")

    if payload_len % (N_GATES * 4) != 0:
        print("Payload is not a multiple of 16 gates x 4 bytes, so the layout differs "
              "from the docs. Send this output so we can work out the format.")
        return None
    rows_per_frame = payload_len // (N_GATES * 4)
    if rows_per_frame != N_DOPPLER:
        print(f"Each frame holds {rows_per_frame} row(s) of 16 gates (not 20). "
              f"Grouping every {N_DOPPLER} rows into one map - check the plots look sensible.")

    raw = np.frombuffer(b"".join(b[:payload_len] for b in good), dtype="<u4")
    kind = choose_dtype(raw, dtype)
    values = raw.view("<f4").astype(np.float64) if kind == "float32" else raw.astype(np.float64)
    print(f"Interpreting cells as: {kind}  (override with --dtype uint32/float32)")

    rows = values.reshape(-1, N_GATES)
    n_maps = rows.shape[0] // N_DOPPLER
    if n_maps == 0:
        print("Not enough data for one full 20 x 16 map.")
        return None
    maps = rows[:n_maps * N_DOPPLER].reshape(n_maps, N_DOPPLER, N_GATES)

    mean_map = maps.mean(axis=0)
    strongest_dop, strongest_gate = np.unravel_index(mean_map.argmax(), mean_map.shape)
    print(f"Decoded {n_maps} range-Doppler maps, shape (frames, Doppler, gates) = {maps.shape}")
    print(f"Value range: min {values.min():.3g}, median {np.median(values):.3g}, max {values.max():.3g}")
    print(f"Strongest average cell: Doppler bin {strongest_dop}, gate {strongest_gate} "
          f"(~{strongest_gate * GATE_M:.1f}-{(strongest_gate + 1) * GATE_M:.1f} m)")
    print("Tip: in an EMPTY room the strongest Doppler bin is usually zero velocity "
          "(static objects). Moving targets show up in the other bins.")

    if out_path:
        npy = Path(out_path).with_suffix(".npy")
        np.save(npy, maps)
        print(f"Saved maps to {npy}")

    if plot:
        make_plots(maps, duration, out_path, show)
    return maps


def make_plots(maps: np.ndarray, duration, out_path, show=False):
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed - skipping plots (pip install matplotlib)")
        return

    def db(x):
        return 10 * np.log10(np.maximum(x, 1e-12) + 1)

    n = maps.shape[0]
    t_end = duration if duration else n
    t_label = "time (s)" if duration else "frame"

    fig, ax = plt.subplots(1, 3, figsize=(16, 4.8))

    im = ax[0].imshow(db(maps.mean(axis=0)).T, origin="lower", aspect="auto", cmap="viridis",
                      extent=[-0.5, N_DOPPLER - 0.5, 0, N_GATES * GATE_M])
    ax[0].set(title="Average range-Doppler map", xlabel="Doppler bin", ylabel="range (m)")
    fig.colorbar(im, ax=ax[0], label="dB")

    range_time = db(maps.sum(axis=1)).T          # (gates, frames)
    im = ax[1].imshow(range_time, origin="lower", aspect="auto", cmap="viridis",
                      extent=[0, t_end, 0, N_GATES * GATE_M])
    ax[1].set(title="Range vs time", xlabel=t_label, ylabel="range (m)")
    fig.colorbar(im, ax=ax[1], label="dB")

    doppler_time = db(maps.sum(axis=2)).T        # (Doppler, frames)
    im = ax[2].imshow(doppler_time, origin="lower", aspect="auto", cmap="viridis",
                      extent=[0, t_end, -0.5, N_DOPPLER - 0.5])
    ax[2].set(title="Doppler vs time (micro-Doppler)", xlabel=t_label, ylabel="Doppler bin")
    fig.colorbar(im, ax=ax[2], label="dB")

    fig.tight_layout()
    if out_path:
        png = Path(out_path).with_suffix(".png")
        fig.savefig(png, dpi=130)
        print(f"Saved plots to {png}")
    if show:
        plt.show()      # opens a window; the script continues after you close it
    plt.close(fig)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description="HMMD Debug-mode capture & analysis")
    ap.add_argument("--list-ports", action="store_true", help="list serial ports and exit")
    ap.add_argument("--port", help="serial port, e.g. COM3 or /dev/ttyUSB0 (auto if only one)")
    ap.add_argument("--seconds", type=float, default=10, help="recording length (default 10)")
    ap.add_argument("--name", default="test", help="file name prefix (default 'test')")
    ap.add_argument("--mode", choices=MODES, default="debug", help="mode to set (default debug)")
    ap.add_argument("--analyze", metavar="FILE", nargs="+",
                    help="analyze existing .bin file(s) instead of recording (wildcards OK)")
    ap.add_argument("--dtype", choices=["auto", "uint32", "float32"], default="auto",
                    help="how to read each 4-byte cell (default: auto-detect)")
    ap.add_argument("--no-plot", action="store_true", help="don't save the plots")
    ap.add_argument("--show", action="store_true", help="also open the plots in a window")
    args = ap.parse_args()

    if args.list_ports:
        list_serial_ports()
        return

    if args.analyze:
        paths = []
        for pattern in args.analyze:      # expand wildcards ourselves (PowerShell doesn't)
            p = Path(pattern)
            paths += sorted(p.parent.glob(p.name)) if any(c in p.name for c in "*?[") else [p]
        for path in paths:
            print(f"\n##### {path}")
            data = path.read_bytes()
            meta = path.with_suffix(".json")
            duration = json.loads(meta.read_text()).get("duration_s") if meta.exists() else None
            analyze(data, duration, path, args.dtype, plot=not args.no_plot, show=args.show)
        return

    try:
        import serial  # noqa: F401
    except ImportError:
        sys.exit("pyserial is not installed. Run:  pip install pyserial")

    label = args.name.split("_")[0].lower()
    if label not in KNOWN_LABELS:
        print(f"WARNING: name starts with '{label}', expected one of {sorted(KNOWN_LABELS)}. "
              "The classifier uses the first word of the name as the label.")

    port = pick_port(args.port)
    data, duration, out = capture(port, args.seconds, args.mode, args.name)
    analyze(data, duration, out, args.dtype, plot=not args.no_plot, show=args.show)


if __name__ == "__main__":
    main()
