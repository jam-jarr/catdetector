/*
 * ============================================================================
 *  HMMD mmWave Sensor (S3KM1110) — Doppler RDMAP / Report CSV Logger
 * ============================================================================
 *
 *  Purpose
 *  -------
 *  Put the Waveshare HMMD module into DEBUG mode (raw range-Doppler map) or
 *  REPORT mode (16 per-gate energies + module's own presence decision) and
 *  stream every frame to the PC as CSV, for offline feature engineering and
 *  supervised training of a cat-vs-human classifier.
 *
 *  Board
 *  -----
 *  Classic ESP32 DevKit (WROOM-32) via CP2102/CH340 USB-UART bridge.
 *  `Serial`  = USB bridge -> PC   (log link, 921600)
 *  `Serial2` = radar UART         (115200, fixed; no baud-write command exists)
 *
 *  Wiring
 *  ------
 *      HMMD 3V3  -> ESP32 3V3
 *      HMMD GND  -> ESP32 GND
 *      HMMD TX   -> ESP32 GPIO16   (RADAR_RX_PIN)
 *      HMMD RX   -> ESP32 GPIO17   (RADAR_TX_PIN)
 *      HMMD OT2  -> (unused here; dead in debug/report mode, do not rely on it)
 *
 *  IMPORTANT BANDWIDTH NOTE
 *  ------------------------
 *  A debug frame is 4 + (20*16*4) + 4 = 1288 bytes. At the module's ~10 Hz
 *  refresh that is ~12.9 kB/s of binary, which the radar link at 115200
 *  (~11.5 kB/s) CANNOT sustain. Expect ~10% frame loss in debug mode and
 *  watch the `#STAT` line. That is a hardware limit, not a bug.
 *
 *  Serial commands (single keystroke, newline optional)
 *  ---------------------------------------------------
 *      d      debug mode  (RDMAP, 20 Doppler x 16 range)     <- Doppler
 *      r      report mode (presence + distance + 16 energies)
 *      x      raw passthrough (hex dump of every radar byte; format probing)
 *      c      label = cat
 *      h      label = human
 *      n      label = empty / no target
 *      b      label = human + cat
 *      o      label = other / false positive
 *      0      label = unlabeled
 *      1..9   log every Nth frame (decimation, default 1)
 *      p      pause / resume
 *      v      toggle 32-bit cell interpretation (float32 <-> uint32)
 *      ?      re-print schema / help
 *
 *  CSV wire format
 *  ---------------
 *      #SCHEMA dev=hmmd mode=debug dop=20 rng=16 ts=us cells=f32
 *      #LABEL  <ts_us> <label>
 *      #STAT   ok=.. sync=.. fps=.. bytes=.. retry=..
 *      <ts_us>,<frame>,<label>,<cell 0>,<cell 1>,... <cell 319>
 *
 *  Column order follows the module's own ordering: all 16 range gates of
 *  Doppler bin 0 first, then bin 1, ...  Column c -> bin = c/16, gate = c%16.
 *  The host script expands this to `d<bin>g<gate>` names.
 * ============================================================================
 */

#include <Arduino.h>
#include <esp_timer.h>
#include <stdarg.h>
#include <string.h>
#include <math.h>

/* ------------------------------------------------------------------ config */

#define RADAR_RX_PIN   16
#define RADAR_TX_PIN   17

#define RADAR_BAUD     115200
#define LOG_BAUD       921600   // 460800 also works; 115200 does NOT
#define LOG_TX_BUFSZ   16384
#define RADAR_RX_BUFSZ 8192

#define CSV_SIGDIG     4        // significant digits per cell (~10 bytes/cell)
#define OUT_BUF_SZ     4608

/* RDMAP geometry */
#define DOP_BINS       20
#define RNG_GATES      16
#define CELLS          (DOP_BINS * RNG_GATES)          /* 320  */
#define RDMAP_BYTES    (CELLS * 4)                     /* 1280 */
#define DBG_FRAME_SZ   (4 + RDMAP_BYTES + 4)           /* 1288 */

/* Mode-set command values for command 0x0012 */
#define RADAR_MODE_DEBUG   0x00000000UL
#define RADAR_MODE_REPORT  0x00000004UL
#define RADAR_MODE_NORMAL  0x00000064UL

static const uint8_t DBG_HDR[4]  = { 0xAA, 0xBF, 0x10, 0x14 };
static const uint8_t DBG_TAIL[4] = { 0xFD, 0xFC, 0xFB, 0xFA };
static const uint8_t REP_HDR[4]  = { 0xF4, 0xF3, 0xF2, 0xF1 };
static const uint8_t REP_TAIL[4] = { 0xF8, 0xF7, 0xF6, 0xF5 };

/* Labels */
#define LBL_UNLABELED  0
#define LBL_EMPTY      1
#define LBL_HUMAN      2
#define LBL_CAT        3
#define LBL_BOTH       4
#define LBL_OTHER      5

/* ------------------------------------------------------------------- state */

enum LogMode { LM_DEBUG, LM_REPORT, LM_RAW };
static LogMode mode = LM_DEBUG;

static uint8_t  label        = LBL_UNLABELED;
static uint32_t stride       = 1;
static uint32_t strideCount  = 0;
static bool     paused       = false;
static bool     cellsAreF32  = false;  /* resolved interpretation (u32 is the truth here) */
static bool     cellAuto     = true;   /* keep auto-detecting until the user overrides */
static bool     cellDetected = false;
static uint8_t  cellDetectTries = 0;

static int64_t  lastFrameUs  = 0;
static int64_t  lastStatUs   = 0;
static uint32_t lastStatFrames = 0;
static uint32_t rxFrames     = 0;   /* every validated frame, pre-filter */
static uint32_t emitted      = 0;
static uint32_t syncLosses   = 0;
static uint32_t radarBytes   = 0;
static uint32_t retries      = 0;
static bool     gaveUp       = false;

static char     outBuf[OUT_BUF_SZ];

/* rolling window of recent radar bytes, for #STALL diagnostics */
static uint8_t  rawTail[64];
static size_t   rawTailLen = 0;

/* parser buffers (declared here so the emitters can see them) */
static uint8_t dbgFrame[DBG_FRAME_SZ];
static size_t  dbgLen = 0;
static uint8_t repFrame[256];
static size_t  repLen = 0;
static uint8_t rawLine[32];
static size_t  rawLineLen = 0;

/* -------------------------------------------------------------- utilities */

static size_t app(char *buf, size_t cap, size_t o, const char *fmt, ...) {
    if (o + 2 >= cap) return cap - 1;
    va_list ap;
    va_start(ap, fmt);
    int n = vsnprintf(buf + o, cap - o, fmt, ap);
    va_end(ap);
    if (n < 0) return o;
    if ((size_t)n >= cap - o) return cap - 1;
    return o + (size_t)n;
}

static void emitComment(const char *fmt, ...) {
    char b[384];
    int n = snprintf(b, sizeof b, "#");
    va_list ap;
    va_start(ap, fmt);
    n += vsnprintf(b + n, sizeof b - n, fmt, ap);
    va_end(ap);
    if (n > (int)sizeof b - 2) n = (int)sizeof b - 2;
    b[n++] = '\n';
    Serial.write((const uint8_t *)b, n);
}

static void pushRawTail(uint8_t b) {
    if (rawTailLen < sizeof rawTail) {
        rawTail[rawTailLen++] = b;
    } else {
        memmove(rawTail, rawTail + 1, sizeof rawTail - 1);
        rawTail[sizeof rawTail - 1] = b;
    }
}

/* ---------------------------------------------------------- radar control */

static void sendRadarMode(uint32_t value) {
    uint8_t f[18] = {
        0xFD, 0xFC, 0xFB, 0xFA,   /* header          */
        0x08, 0x00,               /* in-frame length  */
        0x12, 0x00,               /* command 0x0012  */
        0x00, 0x00,               /* ack slot        */
        0, 0, 0, 0,               /* 4-byte value    */
        0x04, 0x03, 0x02, 0x01    /* tail            */
    };
    f[10] = (uint8_t)(value & 0xFF);
    f[11] = (uint8_t)((value >> 8) & 0xFF);
    f[12] = (uint8_t)((value >> 16) & 0xFF);
    f[13] = (uint8_t)((value >> 24) & 0xFF);
    Serial2.write(f, sizeof f);
    Serial2.flush();
}

static const char *modeName(LogMode m) {
    switch (m) {
        case LM_DEBUG:  return "debug";
        case LM_REPORT: return "report";
        default:        return "raw";
    }
}

static void emitSchema() {
    const char *cellStr = cellAuto ? (cellDetected ? (cellsAreF32 ? "f32" : "u32") : "auto")
                                   : (cellsAreF32 ? "f32" : "u32");
    if (mode == LM_DEBUG) {
        emitComment("SCHEMA dev=hmmd mode=debug dop=%d rng=%d ts=us cells=%s",
                    DOP_BINS, RNG_GATES, cellStr);
    } else if (mode == LM_REPORT) {
        emitComment("SCHEMA dev=hmmd mode=report gates=%d ts=us cells=u16", RNG_GATES);
    } else {
        emitComment("SCHEMA dev=hmmd mode=raw ts=us");
    }
    emitComment("LABELS 0=unlabeled 1=empty 2=human 3=cat 4=human+cat 5=other");
}

/* ------------------------------------------------------- frame emission */

static void emitDebugFrame(int64_t ts) {
    const uint8_t *p = dbgFrame + 4;   /* payload */
    size_t o = 0;
    o = app(outBuf, sizeof outBuf, o, "%lld,%lu,%u",
            (long long)ts, (unsigned long)rxFrames, (unsigned)label);

    for (int c = 0; c < CELLS; c++) {
        if (o >= sizeof outBuf - 24) break;
        uint32_t u;
        memcpy(&u, p + c * 4, 4);       /* ESP32 is little-endian */
        if (cellsAreF32) {
            float f;
            memcpy(&f, &u, 4);
            if (!isfinite(f)) f = 0.0f;
            o = app(outBuf, sizeof outBuf, o, ",%.*g", CSV_SIGDIG, (double)f);
        } else {
            o = app(outBuf, sizeof outBuf, o, ",%lu", (unsigned long)u);
        }
    }
    outBuf[o++] = '\n';
    Serial.write((const uint8_t *)outBuf, o);
}

static void emitReportFrame(int64_t ts, const uint8_t *frame, uint16_t plen) {
    /* payload begins at frame+6: [presence:1][dist_cm:2][gates:32] */
    uint8_t  presence = frame[6];
    uint16_t dist_cm  = (uint16_t)frame[7] | ((uint16_t)frame[8] << 8);

    size_t o = 0;
    o = app(outBuf, sizeof outBuf, o, "%lld,%lu,%u,%u,%u",
            (long long)ts, (unsigned long)rxFrames, (unsigned)label,
            (unsigned)presence, (unsigned)dist_cm);

    int nbytes = (int)plen - 3;          /* expect 32 */
    if (nbytes > 4 * RNG_GATES) nbytes = 4 * RNG_GATES;
    for (int i = 0; i + 1 < nbytes; i += 2) {
        uint16_t e = (uint16_t)frame[9 + i] | ((uint16_t)frame[10 + i] << 8);
        o = app(outBuf, sizeof outBuf, o, ",%u", (unsigned)e);
    }
    outBuf[o++] = '\n';
    Serial.write((const uint8_t *)outBuf, o);
}

/* ----------------------------------------------------- debug frame parser */

static void dbgResync() {
    for (size_t i = 1; i + 4 <= dbgLen; i++) {
        if (memcmp(dbgFrame + i, DBG_HDR, 4) == 0) {
            size_t n = dbgLen - i;
            memmove(dbgFrame, dbgFrame + i, n);
            dbgLen = n;
            return;
        }
    }
    /* no full header left; keep a short suffix that could start one */
    size_t keep = 0;
    for (int k = 3; k >= 1; k--) {
        if (dbgLen >= (size_t)k && memcmp(dbgFrame + dbgLen - k, DBG_HDR, k) == 0) {
            keep = (size_t)k;
            break;
        }
    }
    memmove(dbgFrame, dbgFrame + dbgLen - keep, keep);
    dbgLen = keep;
}

/*
 * The vendor wiki says each cell is "4 (square of the amplitude)" without
 * stating the type. On real hardware these are unsigned integers: interpreting
 * them as float32 yields denormals (< 1.18e-38), e.g. 29494 reads as 4.133e-41.
 * Detect that automatically so the wrong interpretation cannot silently ship.
 */
static void detectCells() {
    if (!cellAuto || cellDetected) return;
    if (cellDetectTries > 40) { cellDetected = true; return; }

    const uint8_t *p = dbgFrame + 4;
    int nonzero = 0, denorm = 0;
    for (int c = 0; c < CELLS; c++) {
        uint32_t u;
        memcpy(&u, p + c * 4, 4);
        if (u == 0) continue;
        float f;
        memcpy(&f, &u, 4);
        nonzero++;
        if (fabsf(f) < 1.17549435e-38f) denorm++;   /* denormal => int bit pattern */
    }

    /* Too sparse to judge; wait for a frame with real content. */
    if (nonzero < CELLS / 8) { cellDetectTries++; return; }

    cellDetected = true;
    cellsAreF32  = (denorm * 2 < nonzero);
    emitComment("DETECT cells=%s denorm=%d/%d",
                cellsAreF32 ? "f32" : "u32", denorm, nonzero);
    emitSchema();
}

static void onDebugFrame(int64_t ts) {
    rxFrames++;
    lastFrameUs = ts;
    detectCells();

    bool want = !paused;
    if (want && stride > 1) {
        want = (++strideCount % stride) == 0;
    }
    if (want) {
        emitDebugFrame(ts);
        emitted++;
    }
    dbgLen = 0;
}

static void feedDebugByte(uint8_t b) {
    if (dbgLen < DBG_FRAME_SZ) dbgFrame[dbgLen++] = b;

    if (dbgLen < 4) {
        while (dbgLen > 0 && memcmp(dbgFrame, DBG_HDR, dbgLen) != 0) {
            memmove(dbgFrame, dbgFrame + 1, --dbgLen);
        }
        return;
    }

    if (memcmp(dbgFrame, DBG_HDR, 4) != 0) {
        dbgResync();
        return;
    }

    if (dbgLen == DBG_FRAME_SZ) {
        if (memcmp(dbgFrame + DBG_FRAME_SZ - 4, DBG_TAIL, 4) == 0) {
            onDebugFrame(esp_timer_get_time());
        } else {
            syncLosses++;
            dbgResync();
        }
    }
}

/* ---------------------------------------------------- report frame parser */

static void repResync() {
    for (size_t i = 1; i + 4 <= repLen; i++) {
        if (memcmp(repFrame + i, REP_HDR, 4) == 0) {
            size_t n = repLen - i;
            memmove(repFrame, repFrame + i, n);
            repLen = n;
            return;
        }
    }
    size_t keep = 0;
    for (int k = 3; k >= 1; k--) {
        if (repLen >= (size_t)k && memcmp(repFrame + repLen - k, REP_HDR, k) == 0) {
            keep = (size_t)k;
            break;
        }
    }
    memmove(repFrame, repFrame + repLen - keep, keep);
    repLen = keep;
}

static void onReportFrame(int64_t ts, uint16_t plen) {
    rxFrames++;
    lastFrameUs = ts;

    bool want = !paused;
    if (want && stride > 1) {
        want = (++strideCount % stride) == 0;
    }
    if (want) {
        emitReportFrame(ts, repFrame, plen);
        emitted++;
    }
}

static void feedReportByte(uint8_t b) {
    if (repLen >= sizeof repFrame) repLen = 0;
    repFrame[repLen++] = b;

    for (;;) {
        while (repLen > 0 &&
               memcmp(repFrame, REP_HDR, repLen < 4 ? repLen : 4) != 0) {
            memmove(repFrame, repFrame + 1, --repLen);
        }
        if (repLen < 6) return;

        uint16_t plen  = (uint16_t)repFrame[4] | ((uint16_t)repFrame[5] << 8);
        size_t   total = 4 + 2 + (size_t)plen + 4;
        if (total > sizeof repFrame) {
            repLen = 0;
            syncLosses++;
            return;
        }
        if (repLen < total) return;

        if (memcmp(repFrame + total - 4, REP_TAIL, 4) != 0) {
            syncLosses++;
            repResync();
            if (repLen < 6) return;
            continue;
        }

        onReportFrame(esp_timer_get_time(), plen);
        repLen -= total;
        memmove(repFrame, repFrame + total, repLen);
        if (repLen == 0) return;
    }
}

/* ------------------------------------------------------------- raw passthru */

static void feedRawByte(uint8_t b) {
    rawLine[rawLineLen++] = b;
    if (rawLineLen == sizeof rawLine) {
        char h[3 * sizeof rawLine + 1] = {0};
        size_t o = 0;
        for (size_t i = 0; i < rawLineLen; i++) {
            o += (size_t)snprintf(h + o, sizeof h - o, "%02X ", rawLine[i]);
        }
        emitComment("RAW %lld %s", (long long)esp_timer_get_time(), h);
        rawLineLen = 0;
    }
}

/* ----------------------------------------------------------- diagnostics */

static void emitStats(int64_t now) {
    int64_t dt = now - lastStatUs;
    double fps = dt > 0 ? (double)(rxFrames - lastStatFrames) * 1000000.0 / (double)dt : 0.0;
    lastStatFrames = rxFrames;
    lastStatUs = now;
    emitComment("STAT ok=%lu emit=%lu sync=%lu fps=%.2f bytes=%lu retry=%lu up=%lldms",
                (unsigned long)rxFrames, (unsigned long)emitted,
                (unsigned long)syncLosses, fps, (unsigned long)radarBytes,
                (unsigned long)retries, (long long)(now / 1000));
}

static void emitStall(int64_t now) {
    char h[3 * sizeof rawTail + 1] = {0};
    size_t o = 0;
    for (size_t i = 0; i < rawTailLen; i++) {
        o += (size_t)snprintf(h + o, sizeof h - o, "%02X ", rawTail[i]);
    }
    emitComment("STALL mode=%s up=%lldms last_ok=%lldms tail=%s",
                modeName(mode), (long long)(now / 1000),
                (long long)(lastFrameUs / 1000), h);
}

/* -------------------------------------------------------------- commands */

static void setLabel(uint8_t l) {
    label = l;
    emitComment("LABEL %lld %u", (long long)esp_timer_get_time(), (unsigned)l);
}

static void switchMode(LogMode m) {
    mode = m;
    dbgLen = 0;
    repLen = 0;
    rawLineLen = 0;
    lastFrameUs = esp_timer_get_time();
    retries = 0;
    gaveUp = false;
    strideCount = 0;
    if (cellAuto) {
        cellDetected = false;
        cellDetectTries = 0;
    }

    if (m == LM_DEBUG) {
        sendRadarMode(RADAR_MODE_DEBUG);
    } else if (m == LM_REPORT) {
        sendRadarMode(RADAR_MODE_REPORT);
    }
    emitSchema();
}

static void handleCommands() {
    while (Serial.available() > 0) {
        int c = Serial.read();
        if (c < 0) break;

        switch (c) {
            case 'd': switchMode(LM_DEBUG);  break;
            case 'r': switchMode(LM_REPORT); break;
            case 'x': switchMode(LM_RAW);    break;

            case 'c': setLabel(LBL_CAT);   break;
            case 'h': setLabel(LBL_HUMAN); break;
            case 'n': setLabel(LBL_EMPTY); break;
            case 'b': setLabel(LBL_BOTH);  break;
            case 'o': setLabel(LBL_OTHER); break;
            case '0': setLabel(LBL_UNLABELED); break;

            case '1': case '2': case '3': case '4':
            case '5': case '6': case '7': case '8': case '9':
                stride = (uint32_t)(c - '0');
                emitComment("STRIDE %lu", (unsigned long)stride);
                break;

            case 'p':
                paused = !paused;
                emitComment("PAUSE %u", (unsigned)paused);
                break;

            case 'v':
                /* cycle: auto -> f32 -> u32 -> auto */
                if (cellAuto) {
                    cellAuto = false;
                    cellsAreF32 = true;
                } else if (cellsAreF32) {
                    cellsAreF32 = false;
                } else {
                    cellAuto = true;
                    cellDetected = false;
                    cellDetectTries = 0;
                    cellsAreF32 = false;
                }
                emitComment("CELLMODE %s", cellAuto ? "auto"
                                 : (cellsAreF32 ? "f32" : "u32"));
                emitSchema();
                break;

            case '?':
                emitSchema();
                break;

            default:
                break; /* swallow CR/LF and noise */
        }
    }
}

/* ------------------------------------------------------------------ setup */

void setup() {
    Serial.setTxBufferSize(LOG_TX_BUFSZ);
    Serial.begin(LOG_BAUD);
    Serial.setDebugOutput(false);

    Serial2.setRxBufferSize(RADAR_RX_BUFSZ);
    Serial2.begin(RADAR_BAUD, SERIAL_8N1, RADAR_RX_PIN, RADAR_TX_PIN);

    delay(150);

    emitComment("HMMD_DOPPLER built=%s %s", __DATE__, __TIME__);
    emitComment("CFG log_baud=%d radar_baud=%d dbg_frame=%d cells=%d sigdig=%d",
                LOG_BAUD, RADAR_BAUD, DBG_FRAME_SZ, CELLS, CSV_SIGDIG);

    /* The mode setting is volatile: (re)assert it on every boot. */
    switchMode(LM_DEBUG);

    Serial2.flush();
    while (Serial2.available() > 0) Serial2.read();

    lastFrameUs = esp_timer_get_time();
    lastStatUs  = lastFrameUs;
    lastStatFrames = rxFrames;
}

/* ------------------------------------------------------------------- loop */

void loop() {
    handleCommands();

    int avail = Serial2.available();
    for (int i = 0; i < avail; i++) {
        int b = Serial2.read();
        if (b < 0) break;
        uint8_t u = (uint8_t)b;
        radarBytes++;
        pushRawTail(u);

        switch (mode) {
            case LM_DEBUG:  feedDebugByte(u);  break;
            case LM_REPORT: feedReportByte(u); break;
            case LM_RAW:    feedRawByte(u);    break;
        }
    }

    int64_t now = esp_timer_get_time();

    if (now - lastStatUs >= 5000000LL) {
        emitStats(now);
    }

    /* Auto-recovery: re-assert the radar mode if the stream goes quiet. */
    if (mode != LM_RAW && !gaveUp && now - lastFrameUs > 3000000LL) {
        if (retries < 10) {
            retries++;
            emitStall(now);
            if (mode == LM_DEBUG)  sendRadarMode(RADAR_MODE_DEBUG);
            if (mode == LM_REPORT) sendRadarMode(RADAR_MODE_REPORT);
            lastFrameUs = now;
        } else {
            gaveUp = true;
            emitComment("GIVEUP no frames after %lu retries; try 'x' for raw probe",
                        (unsigned long)retries);
        }
    }
}
