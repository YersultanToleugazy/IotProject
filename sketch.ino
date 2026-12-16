// Smart rain protection - ESP32 firmware (same logic as simulation.py)
// Libraries: DHT sensor library, ESP32Servo, PubSubClient, ArduinoJson
#include <WiFi.h>
#include <PubSubClient.h>
#include <DHT.h>
#include <ESP32Servo.h>
#include <ArduinoJson.h>

#define DHT_PIN   15
#define RAIN_PIN  34      // ADC1 channel: rain module AO (Wokwi: slide potentiometer)
#define SERVO_PIN 18
#define LED_PIN   2

const char* WIFI_SSID = "Wokwi-GUEST";
const char* WIFI_PASS = "";
const char* MQTT_HOST = "broker.hivemq.com";
const uint16_t MQTT_PORT = 1883;

const unsigned long SAMPLE_MS = 5000;   // sampling period
const int OPEN_TH = 1200;               // ADC value below which the plate is dry
int closeTh = 2000;                     // ADC value above which the plate is wet
int nClose  = 2;                        // samples above threshold needed to close (10 s)
const int nOpen = 12;                   // samples below threshold needed to open (60 s)

DHT dht(DHT_PIN, DHT22);
Servo canopy;
WiFiClient net;
PubSubClient mqtt(net);

int above = 0, below = 0;
bool closed = false;
unsigned long lastSample = 0;

// Forecast from the ML service: {"p_rain":0.62}. Tier "watch" (p >= 0.34) makes the
// controller react faster; tier "normal" restores the default parameters.
void onMessage(char* topic, byte* payload, unsigned int len) {
  StaticJsonDocument<128> doc;
  if (deserializeJson(doc, payload, len)) return;
  float p = doc["p_rain"] | 0.0f;
  if (p >= 0.34f) { closeTh = 1500; nClose = 1; }
  else            { closeTh = 2000; nClose = 2; }
}

void connectNet() {
  if (WiFi.status() != WL_CONNECTED) WiFi.begin(WIFI_SSID, WIFI_PASS);
  if (WiFi.status() == WL_CONNECTED && !mqtt.connected()) {
    if (mqtt.connect("smart-rain-esp32")) mqtt.subscribe("smart-rain/forecast");
  }
}

void setCanopy(bool close) {
  closed = close;
  canopy.write(close ? 90 : 0);
  digitalWrite(LED_PIN, close ? HIGH : LOW);
  if (mqtt.connected()) mqtt.publish("smart-rain/alert", close ? "canopy closed" : "canopy open");
}

void setup() {
  pinMode(LED_PIN, OUTPUT);
  dht.begin();
  canopy.attach(SERVO_PIN);
  canopy.write(0);                       // safe default: open
  WiFi.mode(WIFI_STA);
  mqtt.setServer(MQTT_HOST, MQTT_PORT);
  mqtt.setCallback(onMessage);
}

void loop() {
  mqtt.loop();                           // non-blocking; local control never waits for the network
  if (millis() - lastSample < SAMPLE_MS) return;
  lastSample = millis();

  float t = dht.readTemperature();
  float h = dht.readHumidity();
  int raw = analogRead(RAIN_PIN);
  bool valid = !isnan(t) && !isnan(h) && t > -40 && t < 80 && h >= 0 && h <= 100;

  // --- control decision (edge, does not depend on Wi-Fi/MQTT) ---
  above = (raw >= closeTh) ? above + 1 : 0;
  below = (raw <= OPEN_TH) ? below + 1 : 0;
  if (!closed && above >= nClose) setCanopy(true);
  else if (closed && below >= nOpen) setCanopy(false);

  // --- telemetry ---
  connectNet();
  if (mqtt.connected() && valid) {
    StaticJsonDocument<192> doc;
    doc["temperature"] = t; doc["humidity"] = h; doc["rain_raw"] = raw;
    doc["rain"] = closed; doc["canopy"] = closed ? "closed" : "open";
    char buf[192];
    serializeJson(doc, buf);
    mqtt.publish("smart-rain/telemetry", buf);
  }
}
