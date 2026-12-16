#include <Wire.h>
#include <esp_timer.h>
#include "MAX30105.h"

#define RESET_SWITCH_PIN 1
#define I2C_SDA 5
#define I2C_SCL 6

// Nominal sampling period: sampleRate(400) / sampleAverage(4) = 100 Hz -> 10000 us
#define SAMPLE_PERIOD_US 10000LL

MAX30105 particleSensor;

// Use a volatile flag instead of resetting directly inside the ISR
volatile bool shouldReset = false;
uint32_t sampleSeq = 0;

void IRAM_ATTR handleResetISR() {
  shouldReset = true;
}

void setup() {
  Serial.begin(115200);

  // Configure GPIO 1 with internal pull-up resistor
  pinMode(RESET_SWITCH_PIN, INPUT_PULLUP);
  attachInterrupt(digitalPinToInterrupt(RESET_SWITCH_PIN), handleResetISR, FALLING);

  Wire.begin(I2C_SDA, I2C_SCL);

  if (!particleSensor.begin(Wire, I2C_SPEED_FAST)) {
    Serial.println("MAX30102 not found. Please check wiring!");
    while (1) {
      // Keep polling the reset button even if trapped in the I2C error loop
      if (shouldReset || digitalRead(RESET_SWITCH_PIN) == LOW) {
        esp_restart();
      }
      delay(10);
    }
  }

  // Standard 100 Hz FIFO setup (400 Hz internal, 4-sample hardware avg -> +6 dB SNR)
  byte ledBrightness = 60;  // 0=Off .. 255=50mA
  byte sampleAverage = 4;   // 400 / 4 = 100 Hz FIFO output rate
  byte ledMode = 2;         // 2 = Red + IR
  int sampleRate = 400;     // 400 sps internal sampling rate
  int pulseWidth = 411;     // 411 us -> 18-bit ADC resolution (0..262143)
  int adcRange = 4096;      // 4096 nA full-scale range (15.63 pA/LSB)

  particleSensor.setup(ledBrightness, sampleAverage, ledMode, sampleRate, pulseWidth, adcRange);
  particleSensor.clearFIFO();

  Serial.println("PPG FIFO 100Hz system ready!");
}

void loop() {
  // Check reset flag at the beginning of each loop iteration
  if (shouldReset) {
    Serial.println("Resetting system...");
    Serial.flush(); // Wait for hardware TX buffer to drain
    esp_restart();
  }

  // Pull all newly available samples from hardware FIFO into library buffer
  particleSensor.check();
  uint8_t count = particleSensor.available();

  if (count == 0) {
    delay(1);
    return;
  }

  // 64-bit hardware microsecond timestamp of the newest sample in this batch
  int64_t nowUs = esp_timer_get_time();

  for (uint8_t i = 0; i < count; i++) {
    uint32_t rawRed = particleSensor.getFIFORed();
    uint32_t rawIR  = particleSensor.getFIFOIR();
    particleSensor.nextSample();

    // Back-interpolate timestamps if >1 sample accumulated in the FIFO
    int64_t sampleUs = nowUs - (int64_t)(count - 1 - i) * SAMPLE_PERIOD_US;
    sampleSeq++;

    // Output UNINVERTED 18-bit raw ADC values so the PC preserves true DC for SpO2
    // and handles AC polarity inversion during filtering/visualization.
    // Packet format: PPG,<seq>,<t_us>,<rawRed>,<rawIR>
    Serial.printf("PPG,%lu,%lld,%lu,%lu\n",
                  (unsigned long)sampleSeq,
                  (long long)sampleUs,
                  (unsigned long)rawRed,
                  (unsigned long)rawIR);
  }
}
