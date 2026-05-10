#include <Wire.h>
#include <Adafruit_AHTX0.h>
#include <SPI.h>
#include <LoRa.h>

#define SS 10
#define RST 9
#define DIO0 2

Adafruit_AHTX0 aht;

void setup() {
  Serial.begin(9600);
  while (!Serial);

  // Initialiser DHT20
  if (!aht.begin()) {
    Serial.println("❌ DHT20 non détecté");
    while (1);
  }
  Serial.println("✅ DHT20 OK");

  // Initialiser LoRa
  LoRa.setPins(SS, RST, DIO0);

  if (!LoRa.begin(868E6)) {
    Serial.println("❌ LoRa init failed");
    while (1);
  }

  // Paramètres LoRa (important)
  LoRa.setSpreadingFactor(7);
  LoRa.setSignalBandwidth(125E3);
  LoRa.setCodingRate4(5);
  LoRa.enableCrc();

  Serial.println("✅ LoRa Ready");
}

void loop() {
  sensors_event_t humidity, temp;
  aht.getEvent(&humidity, &temp);

  float t = temp.temperature;
  float h = humidity.relative_humidity;

  // Créer message
  String message = "Temp:" + String(t) + ",Hum:" + String(h);

  // Envoyer LoRa
  LoRa.beginPacket();
  LoRa.print(message);
  LoRa.endPacket();

  // Debug Serial
  Serial.println("📤 Sent: " + message);

  delay(5000);
}