// Arduino IDE sketch for Waveshare HMMD mmWave Sensor (S3KM1110) on ESP32
// Mode: Default Normal Mode (ASCII output) + optional OT2 GPIO pin

#define RADAR_RX_PIN 16   // Connect to Radar TX (J2 Pin 3)
#define RADAR_TX_PIN 17   // Connect to Radar RX (J2 Pin 4)
#define RADAR_OT2_PIN 4   // Optional: Connect to Radar OT2 (J2 Pin 5)

String rxLine = "";
bool humanPresent = false;
int targetDistanceCm = -1;

void parseNormalLine(String line) {
  line.trim();
  if (line.length() == 0) return;

  if (line.equalsIgnoreCase("ON")) {
    humanPresent = true;
    Serial.println("[UART] Presence: ON");
  } 
  else if (line.equalsIgnoreCase("OFF")) {
    humanPresent = false;
    targetDistanceCm = -1;
    Serial.println("[UART] Presence: OFF");
  } 
  else if (line.startsWith("Range ")) {
    targetDistanceCm = line.substring(6).toInt();
    humanPresent = true;
    Serial.printf("[UART] Target Distance: %d cm (%.2f m)\n",
                  targetDistanceCm, targetDistanceCm / 100.0f);
  } 
  else {
    // Print any unexpected/debug output
    Serial.print("[RAW] ");
    Serial.println(line);
  }
}

void setup() {
  Serial.begin(115200);
  while (!Serial) { delay(10); }

  pinMode(RADAR_OT2_PIN, INPUT);
  Serial2.begin(115200, SERIAL_8N1, RADAR_RX_PIN, RADAR_TX_PIN);

  Serial.println("HMMD mmWave Sensor (Normal Mode) Ready...");
}

void loop() {
  // 1. Non-blocking UART line reader
  while (Serial2.available() > 0) {
    char c = (char)Serial2.read();
    if (c == '\n' || c == '\r') {
      if (rxLine.length() > 0) {
        parseNormalLine(rxLine);
        rxLine = "";
      }
    } else {
      if (rxLine.length() < 64) {
        rxLine += c;
      } else {
        rxLine = ""; // Prevent buffer runaway on noise
      }
    }
  }
}