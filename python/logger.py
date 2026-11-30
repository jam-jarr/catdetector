"""
Record HMMD radar data (Report mode) from the ESP32 into a CSV file.

The ESP32 must run catdetector.ino (Report mode). Close the Arduino Serial
Monitor before running this script - only one program can use the port.

Usage (from the project folder):
    python python/logger.py human_walk_1m              # record until Ctrl+C
    python python/logger.py cat_walk --seconds 20      # record 20 s
    python python/logger.py empty --port COM3          # choose the port
    python python/logger.py --list-ports

Each run saves a new numbered file in data/raw/, e.g.
    data/raw/human_walk_1m_01.csv, data/raw/human_walk_1m_02.csv, ...

NAMING RULE: the first word of the name is the class label used by the
classifier:  human_..., cat_..., empty_..., both_...   (one scenario per file!)
"""

import argparse
import sys
import time
from pathlib import Path

N_GATES = 16
USB_BAUD = 115200           # matches Serial.begin() in catdetector.ino
COLUMNS = ["time_ms", "presence", "distance"] + [f"e{i}" for i in range(N_GATES)]
DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"
KNOWN_LABELS = {"human", "cat", "empty", "both"}


def list_serial_ports():
    from serial.tools import list_ports
    ports = list(list_ports.comports())
    if not ports:
        print("No serial ports found. Is the ESP32 plugged in?")
    for p in ports:
        print(f"  {p.device:12s} {p.description}")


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
    while (DATA_DIR / f"{name}_{i:02d}.csv").exists():
        i += 1
    return DATA_DIR / f"{name}_{i:02d}.csv"


def parse_data_line(line: str):
    """Return the list of 19 ints for a valid CSV data line, else None."""
    parts = line.split(",")
    if len(parts) != len(COLUMNS):
        return None
    try:
        return [int(p) for p in parts]
    except ValueError:
        return None


def main():
    ap = argparse.ArgumentParser(description="Record HMMD Report-mode data to CSV")
    ap.add_argument("name", nargs="?", help="recording name, e.g. human_walk_1m, cat_walk, empty")
    ap.add_argument("--port", help="serial port, e.g. COM3 or /dev/ttyUSB0 (auto if only one)")
    ap.add_argument("--seconds", type=float, default=0, help="stop after N seconds (default: until Ctrl+C)")
    ap.add_argument("--list-ports", action="store_true", help="list serial ports and exit")
    args = ap.parse_args()

    try:
        import serial
    except ImportError:
        sys.exit("pyserial is not installed. Run:  pip install pyserial")

    if args.list_ports:
        list_serial_ports()
        return
    if not args.name:
        ap.error("give a recording name, e.g.  python python/logger.py human_walk_1m")

    label = args.name.split("_")[0].lower()
    if label not in KNOWN_LABELS:
        print(f"WARNING: name starts with '{label}', expected one of {sorted(KNOWN_LABELS)}. "
              "The classifier uses the first word as the label.")

    port = pick_port(args.port)
    ser = serial.Serial()
    ser.port, ser.baudrate, ser.timeout = port, USB_BAUD, 0.2
    ser.dtr = False   # don't reset the ESP32 when opening the port
    ser.rts = False
    try:
        ser.open()
    except serial.SerialException as e:
        sys.exit(f"Could not open {port}: {e}\n"
                 "Is the Arduino Serial Monitor still open? Close it and try again.")
    time.sleep(0.3)
    ser.reset_input_buffer()

    out = next_path(args.name)
    n_rows = 0
    t0 = time.time()
    last_status = t0
    last_row = None

    print(f"Recording '{args.name}' -> {out}")
    print("Press Ctrl+C to stop." if not args.seconds else f"Recording for {args.seconds:.0f} s ...")

    with open(out, "w", newline="") as f:
        f.write(",".join(COLUMNS) + "\n")
        try:
            while True:
                now = time.time()
                if args.seconds and now - t0 >= args.seconds:
                    break

                raw = ser.readline().decode("ascii", errors="ignore").strip()
                if raw:
                    if raw.startswith("#"):
                        print(f"  [ESP32] {raw}")          # info/warning from the sketch
                    else:
                        row = parse_data_line(raw)
                        if row is not None:
                            f.write(raw + "\n")
                            n_rows += 1
                            last_row = row

                if now - last_status >= 1.0:
                    last_status = now
                    if last_row is None:
                        if now - t0 > 3:
                            print("  No data yet - is catdetector.ino uploaded and the "
                                  "Serial Monitor closed?")
                    else:
                        e = last_row[3:]
                        peak = max(range(N_GATES), key=lambda i: e[i])
                        print(f"  {now - t0:5.1f} s  rows={n_rows:5d}  presence={last_row[1]}  "
                              f"distance={last_row[2]:4d} cm  strongest gate={peak:2d} "
                              f"(~{peak * 0.7:.1f}-{(peak + 1) * 0.7:.1f} m)")
        except KeyboardInterrupt:
            pass

    ser.close()
    if n_rows == 0:
        out.unlink()
        print("No data rows received - nothing saved.")
    else:
        print(f"Saved {n_rows} rows ({time.time() - t0:.1f} s) to {out}")


if __name__ == "__main__":
    main()
