/*
  Stella keychain remote (ESP32 / Seeed XIAO ESP32S3)

  One button:
    click          wake her (like saying "Hey Stella")
    hold           hold-to-talk: she listens while it's held, and sends what you said when you let go
    double-click   stop (she stops talking / stops listening)

  It calls Stella's remote endpoint on your PC over your home Wi-Fi (stella/remote.py), with the
  token from secrets.h. The PC's mic does the listening; this is just the button (for now).

  Wiring: a push button between D1 (GPIO 2) and GND. No resistor needed (internal pull-up).
  The XIAO's orange LED (GPIO 21) blinks once when Stella got the press, three times when she didn't.

  Battery: after SLEEP_AFTER_MS without a press it goes into deep sleep (microamps). A press wakes
  it; that first press takes a second or two longer while Wi-Fi reconnects.

  Setup: hardware/esp32_remote/README.md
*/

#include <WiFi.h>
#include <HTTPClient.h>
#include "driver/rtc_io.h"

#if __has_include("secrets.h")
#include "secrets.h"
#else
#error "Copy secrets.example.h to secrets.h and fill in your Wi-Fi and Stella's token first."
#endif

const int BUTTON_PIN = 2;                 // XIAO ESP32S3 pin D1. Any RTC-capable GPIO works (0-21 on the S3)
const int LED_PIN = 21;                   // XIAO ESP32S3 user LED
const bool LED_ACTIVE_LOW = true;

const unsigned long DEBOUNCE_MS = 25;
const unsigned long HOLD_MS = 350;        // held longer than this = hold-to-talk
const unsigned long DOUBLE_MS = 350;      // second click within this = stop
const unsigned long SLEEP_AFTER_MS = 5UL * 60UL * 1000UL;   // deep sleep after 5 idle minutes (0 = never)
const unsigned long WIFI_TIMEOUT_MS = 8000;

enum State { IDLE, PRESSED, HOLDING, RELEASED_ONCE, WAIT_UP };
State state = IDLE;
unsigned long pressedAt = 0, releasedAt = 0, lastActivity = 0;

// ---------------------------------------------------------------- LED

void led(bool on) { digitalWrite(LED_PIN, (on ^ LED_ACTIVE_LOW) ? HIGH : LOW); }

void blink(int times, int ms) {
  for (int i = 0; i < times; i++) {
    led(true); delay(ms); led(false); if (i + 1 < times) delay(ms);
  }
}

// ---------------------------------------------------------------- button (debounced)

bool rawDown() { return digitalRead(BUTTON_PIN) == LOW; }

bool stableDown = false;
unsigned long changedAt = 0;
bool lastRaw = false;

bool buttonDown() {
  bool r = rawDown();
  unsigned long now = millis();
  if (r != lastRaw) { lastRaw = r; changedAt = now; }
  if (now - changedAt >= DEBOUNCE_MS) stableDown = lastRaw;
  return stableDown;
}

// ---------------------------------------------------------------- Wi-Fi + Stella

bool connectWiFi() {
  if (WiFi.status() == WL_CONNECTED) return true;
  WiFi.mode(WIFI_STA);
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
  unsigned long start = millis();
  while (WiFi.status() != WL_CONNECTED && millis() - start < WIFI_TIMEOUT_MS) {
    led(((millis() / 150) % 2) == 0);     // fast flicker while connecting
    delay(20);
  }
  led(false);
  return WiFi.status() == WL_CONNECTED;
}

// POST /remote/<action> with the token. True if Stella answered 200.
bool press(const char *action) {
  if (!connectWiFi()) { Serial.println("no Wi-Fi"); blink(3, 80); return false; }
  HTTPClient http;
  String url = String("http://") + STELLA_HOST + ":" + String(STELLA_PORT) + "/remote/" + action;
  http.begin(url);
  http.setTimeout(3000);
  http.addHeader("Authorization", String("Bearer ") + STELLA_TOKEN);
  int code = http.POST((uint8_t *)nullptr, 0);
  http.end();
  Serial.printf("%s -> %d\n", action, code);
  if (code == 200) blink(1, 60);
  else blink(3, 80);                      // 401 = token mismatch, 403 = not on the LAN, <0 = PC not reachable
  return code == 200;
}

// ---------------------------------------------------------------- sleep

void goToSleep() {
  Serial.println("sleeping; press the button to wake");
  WiFi.disconnect(true);
  WiFi.mode(WIFI_OFF);
  led(false);
  rtc_gpio_pullup_en((gpio_num_t)BUTTON_PIN);
  rtc_gpio_pulldown_dis((gpio_num_t)BUTTON_PIN);
  esp_sleep_enable_ext0_wakeup((gpio_num_t)BUTTON_PIN, 0);   // wake when the button pulls it LOW
  esp_deep_sleep_start();
}

// The press that woke it from deep sleep: still held once Wi-Fi is up = talk, otherwise a click = wake.
void handleWakePress() {
  unsigned long start = millis();
  if (!connectWiFi()) { blink(3, 80); return; }
  if (rawDown() && millis() - start >= HOLD_MS) {
    press("talk");
    while (rawDown()) delay(10);
    press("release");
  } else {
    press("wake");
    while (rawDown()) delay(10);
  }
}

// ---------------------------------------------------------------- main

void setup() {
  Serial.begin(115200);
  pinMode(LED_PIN, OUTPUT);
  led(false);
  if (esp_sleep_get_wakeup_cause() == ESP_SLEEP_WAKEUP_EXT0) rtc_gpio_deinit((gpio_num_t)BUTTON_PIN);
  pinMode(BUTTON_PIN, INPUT_PULLUP);
  if (esp_sleep_get_wakeup_cause() == ESP_SLEEP_WAKEUP_EXT0) {
    handleWakePress();
  } else {
    connectWiFi();
    blink(2, 120);                        // ready
  }
  lastActivity = millis();
}

void loop() {
  bool down = buttonDown();
  unsigned long now = millis();

  switch (state) {
    case IDLE:
      if (down) { pressedAt = now; state = PRESSED; }
      break;
    case PRESSED:
      if (down && now - pressedAt >= HOLD_MS) { press("talk"); state = HOLDING; }
      else if (!down) { releasedAt = now; state = RELEASED_ONCE; }
      break;
    case HOLDING:
      if (!down) { press("release"); state = IDLE; lastActivity = now; }
      break;
    case RELEASED_ONCE:
      if (down) { press("stop"); state = WAIT_UP; }
      else if (now - releasedAt >= DOUBLE_MS) { press("wake"); state = IDLE; lastActivity = now; }
      break;
    case WAIT_UP:
      if (!down) { state = IDLE; lastActivity = now; }
      break;
  }

  if (state == IDLE && SLEEP_AFTER_MS > 0 && now - lastActivity >= SLEEP_AFTER_MS) goToSleep();
  delay(5);
}
