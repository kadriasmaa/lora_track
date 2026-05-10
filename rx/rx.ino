#include <SPI.h>
#include <LoRa.h>

#define LORA_SS 10
#define LORA_RST 9
#define LORA_DIO0 2
#define LORA_FREQ 868E6 // MHz

void setup() {
  Serial.begin(9600);
  while (!Serial);

  Serial.println("📡 Récepteur LoRa démarrage...");

  LoRa.setPins(LORA_SS, LORA_RST, LORA_DIO0);

  if (!LoRa.begin(LORA_FREQ)) {
    Serial.println("❌ Erreur initialisation LoRa !");
    while (1);
  }

  Serial.println("✅ LoRa prêt !");
  Serial.println("Température,Humidité,RSSI,SNR"); // entête CSV
}

void loop() {
  int packetSize = LoRa.parsePacket();
  if (packetSize) {
    String message = "";
    while (LoRa.available()) {
      message += (char)LoRa.read();
    }

    int rssi = LoRa.packetRssi();
    float snr = LoRa.packetSnr();

    // Extraire Temp et Humidité depuis le message "Temp:23.4,Hum:45.6"
    float t = message.substring(message.indexOf("Temp:") + 5, message.indexOf(",Hum:")).toFloat();
    float h = message.substring(message.indexOf("Hum:") + 4).toFloat();

    // Affichage CSV prêt pour PuTTY/Excel
    Serial.print(t);
    Serial.print(",");
    Serial.print(h);
    Serial.print(",");
    Serial.print(rssi);
    Serial.print(",");
    Serial.println(snr);
  }
}