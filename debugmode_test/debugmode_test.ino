// Debug-mode test sketch for Waveshare HMMD mmWave Sensor (S3KM1110) on ESP32
//
// This sketch is a TRANSPARENT BRIDGE between the laptop (USB) and the radar (UART):
//   - every byte the radar sends is forwarded to the laptop unchanged
//   - every byte the laptop sends is forwarded to the radar unchanged
//
// The Python script python/debug_capture.py does the rest: it sends the
// "set Debug mode" command, records the raw bytes and decodes the
// range-Doppler map (20 Doppler bins x 16 range gates).
//
// Why a bridge? Debug-mode frames are ~1.3 KB each and binary, so printing
// them as text on the ESP32 would be too slow. USB runs at 921600 baud so the
// laptop link is much faster than the radar link (115200) and never drops data.
//
// Same wiring as catdetector.ino. When done testing, re-upload catdetector.ino.

#define RADAR_RX_PIN 16       // ESP32 RX2 <- Radar TX (J2 Pin 3)
#define RADAR_TX_PIN 17       // ESP32 TX2 -> Radar RX (J2 Pin 4)
#define RADAR_BAUD   115200
#define USB_BAUD     921600   // must match USB_BAUD in python/debug_capture.py

uint8_t buf[512];

void setup() {
  Serial.setRxBufferSize(1024);
  Serial.begin(USB_BAUD);

  Serial2.setRxBufferSize(8192);   // large buffer: debug frames are big
  Serial2.begin(RADAR_BAUD, SERIAL_8N1, RADAR_RX_PIN, RADAR_TX_PIN);
  // No text output here on purpose: the USB stream must contain only radar bytes.
}

void loop() {
  // Radar -> laptop
  size_t n = Serial2.available();
  if (n > 0) {
    if (n > sizeof(buf)) n = sizeof(buf);
    n = Serial2.readBytes(buf, n);
    Serial.write(buf, n);
  }

  // Laptop -> radar (mode commands from Python)
  n = Serial.available();
  if (n > 0) {
    if (n > sizeof(buf)) n = sizeof(buf);
    n = Serial.readBytes(buf, n);
    Serial2.write(buf, n);
  }
}
