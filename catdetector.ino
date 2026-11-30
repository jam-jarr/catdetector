
#define RADAR_RX_PIN 16  // ESP32 RX2 <- Radar TX (J2 Pin 3)
#define RADAR_TX_PIN 17  // ESP32 TX2 -> Radar RX (J2 Pin 4)
#define RADAR_BAUD 115200
#define NUM_GATES 16  // 16 range gates, 0.7 m each

// Set-mode command (command code 0x0012), value 0x04 = Report mode
const uint8_t CMD_REPORT_MODE[] = {
  0xFD, 0xFC, 0xFB, 0xFA,  // header
  0x08, 0x00,              // length = 8
  0x12, 0x00,              // command 0x0012 (set mode)
  0x00, 0x00,
  0x04, 0x00, 0x00, 0x00,  // 0x04 = Report mode (0x64 = Normal, 0x00 = Debug)
  0x04, 0x03, 0x02, 0x01   // tail
};

const uint8_t REPORT_HEAD[4] = { 0xF4, 0xF3, 0xF2, 0xF1 };
const uint8_t REPORT_TAIL[4] = { 0xF8, 0xF7, 0xF6, 0xF5 };
const uint8_t ACK_HEAD[4] = { 0xFD, 0xFC, 0xFB, 0xFA };
const uint8_t ACK_TAIL[4] = { 0x04, 0x03, 0x02, 0x01 };

enum FrameType { FRAME_NONE,
                 FRAME_REPORT,
                 FRAME_ACK };
enum ParseState { WAIT_HEADER,
                  READ_LEN,
                  READ_BODY };

// Parser state
ParseState state = WAIT_HEADER;
FrameType frameType = FRAME_NONE;
uint8_t last4[4] = { 0, 0, 0, 0 };  // rolling window to find frame headers
uint8_t lenBuf[2];
uint8_t lenIdx = 0;
uint16_t payloadLen = 0;
uint8_t body[96];  // payload + 4-byte tail
uint16_t bodyIdx = 0;

// Stats / watchdog
unsigned long lastGoodFrameMs = 0;
unsigned long lastResendMs = 0;
unsigned long bytesSinceGood = 0;
unsigned long goodFrames = 0;
unsigned long badFrames = 0;

void sendReportModeCommand() {
  Serial2.write(CMD_REPORT_MODE, sizeof(CMD_REPORT_MODE));
  Serial2.flush();
  Serial.println("# Sent 'set Report mode' command to sensor");
}

void printCsvHeader() {
  Serial.print("time_ms,presence,distance");
  for (int i = 0; i < NUM_GATES; i++) {
    Serial.printf(",e%d", i);
  }
  Serial.println();
}

void handleReportFrame(const uint8_t *p, uint16_t len) {
  // Expected payload: 1 (presence) + 2 (distance) + 16*2 (energies) = 35 bytes
  if (len < 3 + NUM_GATES * 2) {
    badFrames++;
    Serial.printf("# Short report frame (len=%u)\n", len);
    return;
  }

  uint8_t presence = p[0];
  uint16_t distance = p[1] | (p[2] << 8);

  Serial.printf("%lu,%u,%u", millis(), presence, distance);
  for (int i = 0; i < NUM_GATES; i++) {
    uint16_t e = p[3 + 2 * i] | (p[4 + 2 * i] << 8);
    Serial.printf(",%u", e);
  }
  Serial.println();

  goodFrames++;
  lastGoodFrameMs = millis();
  bytesSinceGood = 0;
}

void handleAckFrame(const uint8_t *p, uint16_t len) {
  Serial.print("# ACK from sensor:");
  for (uint16_t i = 0; i < len; i++) {
    Serial.printf(" %02X", p[i]);
  }
  Serial.println();
}

void resetParser() {
  state = WAIT_HEADER;
  frameType = FRAME_NONE;
  lenIdx = 0;
  bodyIdx = 0;
  memset(last4, 0, sizeof(last4));
}

void processByte(uint8_t b) {
  bytesSinceGood++;

  switch (state) {
    case WAIT_HEADER:
      // Shift rolling window and look for a known header
      last4[0] = last4[1];
      last4[1] = last4[2];
      last4[2] = last4[3];
      last4[3] = b;
      if (memcmp(last4, REPORT_HEAD, 4) == 0) {
        frameType = FRAME_REPORT;
      } else if (memcmp(last4, ACK_HEAD, 4) == 0) {
        frameType = FRAME_ACK;
      } else {
        return;
      }
      state = READ_LEN;
      lenIdx = 0;
      break;

    case READ_LEN:
      lenBuf[lenIdx++] = b;
      if (lenIdx == 2) {
        payloadLen = lenBuf[0] | (lenBuf[1] << 8);
        if (payloadLen + 4 > sizeof(body)) {  // garbage length -> resync
          badFrames++;
          resetParser();
          return;
        }
        bodyIdx = 0;
        state = READ_BODY;
      }
      break;

    case READ_BODY:
      body[bodyIdx++] = b;
      if (bodyIdx == payloadLen + 4) {
        const uint8_t *tail = body + payloadLen;
        if (frameType == FRAME_REPORT && memcmp(tail, REPORT_TAIL, 4) == 0) {
          handleReportFrame(body, payloadLen);
        } else if (frameType == FRAME_ACK && memcmp(tail, ACK_TAIL, 4) == 0) {
          handleAckFrame(body, payloadLen);
        } else {
          badFrames++;  // tail mismatch -> drop frame
        }
        resetParser();
      }
      break;
  }
}

void setup() {
  Serial.begin(115200);
  unsigned long t0 = millis();
  while (!Serial && millis() - t0 < 2000) { delay(10); }

  Serial2.begin(RADAR_BAUD, SERIAL_8N1, RADAR_RX_PIN, RADAR_TX_PIN);
  delay(500);  // give the sensor time to boot

  Serial.println("# HMMD mmWave Sensor - Report Mode");
  sendReportModeCommand();
  lastResendMs = millis();
  lastGoodFrameMs = millis();

  printCsvHeader();
}

void loop() {
  while (Serial2.available() > 0) {
    processByte((uint8_t)Serial2.read());
  }

  // Watchdog: if no valid report frame for 3 s, resend the mode command
  unsigned long now = millis();
  if (now - lastGoodFrameMs > 3000 && now - lastResendMs > 3000) {
    if (bytesSinceGood == 0) {
      Serial.println("# No data from sensor at all - check wiring (TX/RX crossed? 3V3/GND?)");
    } else {
      Serial.printf("# Sensor sends data (%lu bytes) but no report frames - still in Normal mode?\n",
                    bytesSinceGood);
    }
    sendReportModeCommand();
    lastResendMs = now;
    bytesSinceGood = 0;
  }
}
