// rx.ino
// Récepteur LoRa — LoRa Track PFE 2026 — VERSION CORRIGÉE
//
// Corrections appliquées :
//   [FIX 1] Paramètres LoRa identiques au TX (SF=7, BW=125kHz, CR=4/5, CRC activé)
//           → RSSI/SNR cohérents avec le dataset d'entraînement
//   [FIX 2] RSSI stocké en float au lieu de int
//           → précision conservée pour la feature la plus importante du modèle
//   [FIX 3] En-tête CSV supprimée du setup()
//           → évite une ligne non-parsable au démarrage / reset Arduino
//   [FIX 4] Vérification de la structure du message avant extraction T/H
//           → évite un float=0.0 si le format du message change

#include <SPI.h>
#include <LoRa.h>

#define LORA_SS   10
#define LORA_RST  9
#define LORA_DIO0 2
#define LORA_FREQ 868E6

void setup() {
  Serial.begin(9600);
  while (!Serial);

  Serial.println("Recepteur LoRa demarrage...");

  LoRa.setPins(LORA_SS, LORA_RST, LORA_DIO0);

  if (!LoRa.begin(LORA_FREQ)) {
    Serial.println("ERREUR initialisation LoRa !");
    while (1);
  }

  // ─── [FIX 1] Paramètres identiques au TX ─────────────────────────────────
  // Ces 4 lignes DOIVENT correspondre exactement à ce qui est dans tx.ino.
  // Si elles diffèrent, les RSSI/SNR mesurés seront décalés par rapport
  // au dataset d'entraînement → prédictions erronées.
  LoRa.setSpreadingFactor(7);       // SF7 — identique TX
  LoRa.setSignalBandwidth(125E3);   // 125 kHz — identique TX
  LoRa.setCodingRate4(5);           // CR 4/5 — identique TX
  LoRa.enableCrc();                 // CRC activé — identique TX
  // ─────────────────────────────────────────────────────────────────────────

  // [FIX 3] En-tête CSV supprimée — le serveur Flask ne sait pas la parser
  // et elle pollue le flux série à chaque reset de l'Arduino.
  // La ligne ci-dessous était présente et causait un "SKIP" silencieux :
  // Serial.println("Température,Humidité,RSSI,SNR");  // ← supprimée

  Serial.println("LoRa pret !");
}

void loop() {
  int packetSize = LoRa.parsePacket();

  if (packetSize) {
    String message = "";
    while (LoRa.available()) {
      message += (char)LoRa.read();
    }

    // [FIX 2] RSSI en float — le modèle ML a été entraîné avec des RSSI float.
    // Stocker en int tronquait la valeur (-84.5 → -84) et réduisait
    // la précision de la feature la plus importante.
    float rssi = (float)LoRa.packetRssi();
    float snr  = LoRa.packetSnr();

    // [FIX 4] Vérification de la structure du message avant d'extraire T et H.
    // Si le TX change de format ou envoie un paquet corrompu,
    // on ignore la ligne plutôt que d'envoyer T=0.0, H=0.0 au modèle.
    if (message.indexOf("Temp:") < 0 || message.indexOf(",Hum:") < 0) {
      Serial.print("SKIP message inattendu: ");
      Serial.println(message);
      return;
    }

    float t = message.substring(
                message.indexOf("Temp:") + 5,
                message.indexOf(",Hum:")
              ).toFloat();

    float h = message.substring(
                message.indexOf("Hum:") + 4
              ).toFloat();

    // Garde-fous — T et H à 0 indiquent un parsing raté (capteur absent, etc.)
    if (t == 0.0 || h == 0.0) {
      Serial.print("SKIP valeurs nulles T=");
      Serial.print(t);
      Serial.print(" H=");
      Serial.println(h);
      return;
    }

    // Format CSV : temperature,humidity,rssi,snr
    // Correspond exactement à parse_csv_line() dans server2.py
    Serial.print(t, 2);
    Serial.print(",");
    Serial.print(h, 2);
    Serial.print(",");
    Serial.print(rssi, 2);   // [FIX 2] 2 décimales conservées
    Serial.print(",");
    Serial.println(snr, 2);
  }
}
