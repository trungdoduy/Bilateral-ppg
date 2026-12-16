#include <Wire.h>
#include <esp_timer.h>
#include "MAX30105.h"

#define RESET_SWITCH_PIN 1
#define I2C_SDA 5
#define I2C_SCL 6

// Chu kỳ lấy mẫu danh định: sampleRate(400) / sampleAverage(4) = 100 Hz -> 10000 us
#define SAMPLE_PERIOD_US 10000LL

MAX30105 particleSensor;

// Dùng cờ báo hiệu thay vì reset trực tiếp trong ISR
volatile bool shouldReset = false;
uint32_t sampleSeq = 0;

void IRAM_ATTR handleResetISR() {
  shouldReset = true;
}

void setup() {
  Serial.begin(115200);

  // Cấu hình chân số 1 kéo lên nội bộ
  pinMode(RESET_SWITCH_PIN, INPUT_PULLUP);
  attachInterrupt(digitalPinToInterrupt(RESET_SWITCH_PIN), handleResetISR, FALLING);

  Wire.begin(I2C_SDA, I2C_SCL);

  if (!particleSensor.begin(Wire, I2C_SPEED_FAST)) {
    Serial.println("Không tìm thấy MAX30102. Kiểm tra kết nối!");
    while (1) {
      // Vẫn kiểm tra nút nhấn reset ngay cả khi kẹt ở vòng lặp lỗi I2C
      if (shouldReset || digitalRead(RESET_SWITCH_PIN) == LOW) {
        esp_restart();
      }
      delay(10);
    }
  }

  // Cấu hình FIFO chuẩn 100 Hz (400 Hz nội bộ, trung bình phần cứng 4 mẫu -> tăng SNR +3 dB)
  byte ledBrightness = 60;  // 0=Off .. 255=50mA
  byte sampleAverage = 4;   // 400 / 4 = 100 Hz đầu ra FIFO
  byte ledMode = 2;         // 2 = Red + IR
  int sampleRate = 400;     // 400 sps nội bộ
  int pulseWidth = 411;     // 411 us -> độ phân giải ADC 18-bit (0..262143)
  int adcRange = 4096;      // Dải dòng toàn thang 4096 nA (15.63 pA/LSB)

  particleSensor.setup(ledBrightness, sampleAverage, ledMode, sampleRate, pulseWidth, adcRange);
  particleSensor.clearFIFO();

  Serial.println("Hệ thống PPG FIFO 100Hz sẵn sàng!");
}

void loop() {
  // Kiểm tra cờ reset ở đầu mỗi vòng lặp
  if (shouldReset) {
    Serial.println("Đang reset hệ thống...");
    Serial.flush(); // Đợi phần cứng đẩy hết dữ liệu trong bộ đệm ra ngoài
    esp_restart();
  }

  // Kéo toàn bộ mẫu mới từ FIFO phần cứng về bộ đệm thư viện
  particleSensor.check();
  uint8_t count = particleSensor.available();

  if (count == 0) {
    delay(1);
    return;
  }

  // Mốc thời gian phần cứng 64-bit (microsecond) của mẫu mới nhất trong đợt đọc
  int64_t nowUs = esp_timer_get_time();

  for (uint8_t i = 0; i < count; i++) {
    uint32_t rawRed = particleSensor.getFIFORed();
    uint32_t rawIR  = particleSensor.getFIFOIR();
    particleSensor.nextSample();

    // Nội suy lùi nếu đợt đọc có >1 mẫu tồn trong FIFO
    int64_t sampleUs = nowUs - (int64_t)(count - 1 - i) * SAMPLE_PERIOD_US;
    sampleSeq++;

    // Xuất dữ liệu thô 18-bit CHƯA ĐẢO để PC giữ nguyên thành phần DC cho SpO2
    // và tự đảo chiều khi lọc/hiển thị dạng sóng.
    // Định dạng: PPG,<seq>,<t_us>,<rawRed>,<rawIR>
    Serial.printf("PPG,%lu,%lld,%lu,%lu\n",
                  (unsigned long)sampleSeq,
                  (long long)sampleUs,
                  (unsigned long)rawRed,
                  (unsigned long)rawIR);
  }
}