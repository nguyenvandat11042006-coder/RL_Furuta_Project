// FURUTA PENDULUM - PPO SWING-UP + BALANCE + EKF + WIFI WEBSOCKET DASHBOARD
// Hardware: ESP32-D0WD-V3 + DRV8825 (1/8) + AS5600 (I2C 400kHz)
// Architecture:
//   - Core 1 (loop): Strict 35 Hz real-time control (AS5600 -> EKF -> PPO -> FastAccelStepper)
//   - Core 0 (networkTask): WiFi (STA + Auto AP Fallback / AP / Dual), WebServer (80), WebSocketsServer (81), mDNS
// Required extra library (Arduino Library Manager): "WebSockets" by Markus Sattler (Links2004)

#include <Arduino.h>
#include <Wire.h>
#include <WiFi.h>
#include <WebServer.h>
#include <ESPmDNS.h>
#include <WebSocketsServer.h>
#include <FastAccelStepper.h>
#include <AS5600.h>

#include "policy_weights.h"
#include "web_ui.h"

// ==================== CAU HINH WIFI ====================
// 0 = Ket noi WiFi nha (STA), neu sau 8 giay khong vao duoc thi TU DONG phat WiFi (AP Fallback)
// 1 = Luon TU PHAT WiFi (AP Mode) - dung khi mang ra ngoai / len truong bao ve
// 2 = Chay song song ca 2 (vua vao WiFi nha, vua tu phat WiFi rieng)
#define WIFI_MODE_SELECT  0

static const char* STA_SSID  = "YOUR_WIFI_SSID";     // <-- Dien ten WiFi nha (2.4 GHz)
static const char* STA_PASS  = "YOUR_WIFI_PASSWORD"; // <-- Dien mat khau WiFi nha
static const char* AP_SSID   = "Furuta-RL-ESP32";       // Ten WiFi khi ESP32 tu phat
static const char* AP_PASS   = "12345678";              // Mat khau AP (>= 8 ky tu)
static const char* MDNS_HOST = "furuta";                // Mo http://furuta.local khi dung WiFi nha

static const uint32_t TELEMETRY_PERIOD_MS = 40;         // 25 Hz gui do thi len WebSocket

// ==================== PHAN CUNG & DIEU KHIEN ====================
#define DIR_PIN     14
#define STEP_PIN    12
#define ENABLE_PIN  27

// Doi thanh -1.0f neu chieu quay dong co hoac encoder thuc te bi nguoc mo phong
#define MOTOR_SIGN  1.0f
#define PEND_SIGN   1.0f

static const float STEPS_PER_REVOLUTION  = 1600.0f;  // 1/8 microstepping
static const float RAD_TO_STEPS          = STEPS_PER_REVOLUTION / (2.0f * PI);
static const float STEPS_TO_RAD          = (2.0f * PI) / STEPS_PER_REVOLUTION;
static const uint32_t MOTOR_MAX_SPEED    = 40000;    // Khop 5.0 rad/s luc train
static const uint32_t MOTOR_ACCELERATION = 45000;    // Khop 150 rad/s^2 luc train

static const float CONTROL_FREQUENCY_HZ  = 35.0f;    // Khop CONTROL_PERIOD_US = 28571 us
static const uint32_t CONTROL_PERIOD_US  = 28571UL;
static const float CONTROL_DT_S          = 1.0f / CONTROL_FREQUENCY_HZ;
static const float VEL_EMA_RC            = 1.0f / (2.0f * PI * 15.0f);

static const float ARM_LIMIT_RAD         = 2.35619449f;  // 135 deg
static const float MOTOR_SAFE_LIMIT_RAD  = 2.18166156f;  // 125 deg
static const float MOTOR_HARD_LIMIT_RAD  = 2.30383461f;  // 132 deg
static const float MAX_ARM_VEL_RAD_S     = 5.0f;
static const float MAX_PEND_VEL_RAD_S    = 50.0f;
static const float ACTION_DELTA_RAD      = 0.30f;
static const float SWING_DELTA_RAD       = 0.35f;  // Luc danh nhe nhang khi o day
static const float SWING_ENERGY_STOP     = 0.60f;  // Nguong nang luong dung bom

FastAccelStepperEngine engine = FastAccelStepperEngine();
FastAccelStepper* stepper = nullptr;
AS5600 as5600;

WebServer server(80);
WebSocketsServer ws(81);

// ==================== DU LIEU DUNG CHUNG 2 CORE ====================
portMUX_TYPE sharedMux = portMUX_INITIALIZER_UNLOCKED;

struct TelemetrySnapshot {
  uint32_t t_ms;
  float arm_deg;
  float th_deg;
  float th_raw_deg;
  float pend_vel;
  float innov_deg;
  float action;
  uint32_t infer_us;
  uint8_t state;       // 0=IDLE, 1=RUN, 2=HARD_LIMIT_STOP
  uint8_t dist_active; // 0=none, 1=kick, 2=sine
};

struct ControlCommand {
  bool req_start;
  bool req_stop;
  bool req_zero;
  int8_t kick_dir;     // -1 (trai), +1 (phai), 0 (khong)
  float kick_mag_rad;
  uint8_t kick_ticks;
  bool sine_en;
  float sine_amp_rad;
  float sine_freq_hz;
  float jog_delta_rad; // Chi dung khi IDLE
};

TelemetrySnapshot sharedTel = {};
ControlCommand sharedCmd = {};

bool rl_enabled = false;
bool hit_hard_limit = false;
float pend_zero_rad = 0.0f, prev_arm_pos = 0.0f, prev_pend_raw = 0.0f;
float arm_vel_f = 0.0f, pend_vel_f = 0.0f;
float prev_action = 0.0f, motor_target_rad = 0.0f;
uint32_t last_loop_us = 0;

// Trang thai nhieu tac dong luc tren Core 1
int8_t active_kick_dir = 0;
float active_kick_mag = 0.0f;
uint8_t active_kick_ticks = 0;
bool active_sine_en = false;
float active_sine_amp = 0.08f;
float active_sine_freq = 1.5f;

static inline float wrap_pi(float a) {
  while (a > PI)  a -= 2.0f * PI;
  while (a < -PI) a += 2.0f * PI;
  return a;
}

// ==================== PHYSICS-BASED EKF (CHUAN HOA) ====================
struct FurutaEKF {
  const float alpha_g = 156.74f;
  const float alpha_d = 0.214f;
  const float alpha_c = 0.815f;
  const float alpha_u = 0.0f; // Doi thanh -1.039f neu kich hoat phan hoi gia toc tay don

  float q_accel = 55.0f;
  float R_th    = 5e-5f;

  float th  = 0.0f;
  float thd = 0.0f;
  float last_innov = 0.0f;
  float P[2][2];

  void reset(float init_theta) {
    th  = wrap_pi(init_theta);
    thd = 0.0f;
    last_innov = 0.0f;
    P[0][0] = 0.01f; P[0][1] = 0.0f;
    P[1][0] = 0.0f;  P[1][1] = 1.0f;
  }

  float pend_accel(float t, float td, float phi_d, float phi_dd) const {
    return alpha_g * sinf(t)
         - alpha_d * td
         + alpha_c * sinf(t) * cosf(t) * (phi_d * phi_d)
         - alpha_u * cosf(t) * phi_dd;
  }

  void update(float z_theta, float phi_d, float phi_dd, float dt) {
    phi_dd = clamp_f(phi_dd, -180.0f, 180.0f);

    const int N_SUB = 4;
    float dt_s  = dt / (float)N_SUB;
    float dt_s2 = dt_s * dt_s;
    float dt_s3 = dt_s2 * dt_s;

    float Q00 = q_accel * (dt_s3 / 3.0f) + 1e-6f * dt_s;
    float Q01 = q_accel * (dt_s2 * 0.5f);
    float Q11 = q_accel * dt_s;

    for (int i = 0; i < N_SUB; ++i) {
      float th_old = th;
      float k1_th  = thd;
      float k1_thd = pend_accel(th, thd, phi_d, phi_dd);
      float th_m   = th  + k1_th  * dt_s;
      float thd_m  = thd + k1_thd * dt_s;
      float k2_th  = thd_m;
      float k2_thd = pend_accel(th_m, thd_m, phi_d, phi_dd);

      th  = wrap_pi(th + 0.5f * (k1_th + k2_th) * dt_s);
      thd = thd + 0.5f * (k1_thd + k2_thd) * dt_s;

      float A21 = alpha_g * cosf(th_old)
                + alpha_c * cosf(2.0f * th_old) * (phi_d * phi_d)
                + alpha_u * sinf(th_old) * phi_dd;
      float F00 = 1.0f,       F01 = dt_s;
      float F10 = A21 * dt_s, F11 = 1.0f - alpha_d * dt_s;

      float FP00 = F00 * P[0][0] + F01 * P[1][0];
      float FP01 = F00 * P[0][1] + F01 * P[1][1];
      float FP10 = F10 * P[0][0] + F11 * P[1][0];
      float FP11 = F10 * P[0][1] + F11 * P[1][1];

      P[0][0] = FP00 * F00 + FP01 * F01 + Q00;
      P[0][1] = FP00 * F10 + FP01 * F11 + Q01;
      P[1][0] = P[0][1];
      P[1][1] = FP10 * F10 + FP11 * F11 + Q11;
    }

    float y = wrap_pi(z_theta - th);
    last_innov = y;

    float S = P[0][0] + R_th;
    if (S < 1e-9f) S = 1e-9f;
    float K0 = P[0][0] / S;
    float K1 = P[1][0] / S;

    th  = wrap_pi(th + K0 * y);
    thd = thd + K1 * y;

    float a = 1.0f - K0;
    float b = -K1;

    float M00 = a * P[0][0];
    float M01 = a * P[0][1];
    float M10 = b * P[0][0] + P[1][0];
    float M11 = b * P[0][1] + P[1][1];

    P[0][0] = M00 * a + K0 * K0 * R_th;
    P[0][1] = M00 * b + M01 + K0 * K1 * R_th;
    P[1][0] = P[0][1];
    P[1][1] = M10 * b + M11 + K1 * K1 * R_th;
  }
};

FurutaEKF ekf;

// ==================== HAM CAM BIEN & RESET ====================
float read_pendulum_raw_rad() {
  float rad = ((float)as5600.readAngle() / 4096.0f) * (2.0f * PI);
  return wrap_pi(PEND_SIGN * (rad - pend_zero_rad));
}

void calibrate_bottom_zero() {
  float sx = 0.0f, sy = 0.0f;
  for (int i = 0; i < 50; ++i) {
    float r = ((float)as5600.readAngle() / 4096.0f) * (2.0f * PI);
    sx += cosf(r); sy += sinf(r); delay(5);
  }
  pend_zero_rad = atan2f(sy, sx);
  if (pend_zero_rad < 0.0f) pend_zero_rad += 2.0f * PI;
}

void reset_state() {
  if (stepper) { stepper->forceStop(); stepper->setCurrentPosition(0); }
  prev_arm_pos = 0.0f;
  prev_pend_raw = read_pendulum_raw_rad();
  arm_vel_f = pend_vel_f = prev_action = motor_target_rad = 0.0f;
  active_kick_ticks = 0;
  hit_hard_limit = false;
  ekf.reset(wrap_pi(prev_pend_raw - PI));
}

// ==================== CORE 0: WIFI + WEB + WEBSOCKET ====================
void handleWsEvent(uint8_t num, WStype_t type, uint8_t* payload, size_t length) {
  if (type != WStype_TEXT) return;
  String msg((const char*)payload, length);
  msg.trim();

  portENTER_CRITICAL(&sharedMux);
  if (msg == "START") {
    sharedCmd.req_start = true;
    sharedCmd.req_stop = false;
  } else if (msg == "STOP") {
    sharedCmd.req_stop = true;
    sharedCmd.req_start = false;
    sharedCmd.sine_en = false;
  } else if (msg == "ZERO") {
    sharedCmd.req_zero = true;
    sharedCmd.req_start = false;
  } else if (msg.startsWith("KICK:")) {
    // Format: KICK:L:0.28:3 hoac KICK:R:0.28:3
    int p1 = msg.indexOf(':', 5);
    int p2 = msg.indexOf(':', p1 + 1);
    if (p1 > 0 && p2 > p1) {
      char dir = msg.charAt(5);
      float mag = msg.substring(p1 + 1, p2).toFloat();
      int ticks = msg.substring(p2 + 1).toInt();
      sharedCmd.kick_dir = (dir == 'L') ? -1 : 1;
      sharedCmd.kick_mag_rad = clamp_f(mag, 0.05f, 0.60f);
      sharedCmd.kick_ticks = (uint8_t)constrain(ticks, 1, 8);
    }
  } else if (msg.startsWith("SINE:")) {
    // Format: SINE:1:0.08:1.5
    int p1 = msg.indexOf(':', 5);
    int p2 = msg.indexOf(':', p1 + 1);
    if (p1 > 0 && p2 > p1) {
      bool en = (msg.charAt(5) == '1');
      float amp = msg.substring(p1 + 1, p2).toFloat();
      float freq = msg.substring(p2 + 1).toFloat();
      sharedCmd.sine_en = en;
      sharedCmd.sine_amp_rad = clamp_f(amp, 0.0f, 0.30f);
      sharedCmd.sine_freq_hz = clamp_f(freq, 0.2f, 5.0f);
    }
  } else if (msg.startsWith("JOG:")) {
    float delta = msg.substring(4).toFloat();
    sharedCmd.jog_delta_rad += clamp_f(delta, -0.35f, 0.35f);
  }
  portEXIT_CRITICAL(&sharedMux);
}

void initWiFi() {
  WiFi.setSleep(false); // Tat che do ngu WiFi de giam do tre WebSocket

#if WIFI_MODE_SELECT == 1
  WiFi.mode(WIFI_AP);
  WiFi.softAP(AP_SSID, AP_PASS);
  Serial.printf("[WiFi AP] SSID: %s | Pass: %s | URL: http://%s\n",
                AP_SSID, AP_PASS, WiFi.softAPIP().toString().c_str());

#elif WIFI_MODE_SELECT == 2
  WiFi.mode(WIFI_AP_STA);
  WiFi.softAP(AP_SSID, AP_PASS);
  WiFi.begin(STA_SSID, STA_PASS);
  Serial.printf("[WiFi DUAL] AP: %s (http://%s) | Dang ket noi STA: %s...\n",
                AP_SSID, WiFi.softAPIP().toString().c_str(), STA_SSID);
  uint32_t t0 = millis();
  while (WiFi.status() != WL_CONNECTED && millis() - t0 < 8000) delay(250);
  if (WiFi.status() == WL_CONNECTED) {
    Serial.printf("[WiFi STA] Da ket noi! URL: http://%s  hoac  http://%s.local\n",
                  WiFi.localIP().toString().c_str(), MDNS_HOST);
  } else {
    Serial.println("[WiFi STA] Khong thay WiFi nha, dung AP o tren.");
  }

#else
  // Che do 0: Thu WiFi nha truoc, khong vao duoc sau 8s -> tu dong bat AP Fallback
  WiFi.mode(WIFI_STA);
  WiFi.begin(STA_SSID, STA_PASS);
  Serial.printf("[WiFi] Dang ket noi WiFi nha '%s'", STA_SSID);
  uint32_t t0 = millis();
  while (WiFi.status() != WL_CONNECTED && millis() - t0 < 8000) {
    delay(250);
    Serial.print(".");
  }
  Serial.println();

  if (WiFi.status() == WL_CONNECTED) {
    Serial.printf("[WiFi STA] OK! Mo trinh duyet: http://%s  hoac  http://%s.local\n",
                  WiFi.localIP().toString().c_str(), MDNS_HOST);
  } else {
    Serial.println("[WiFi] Khong ket noi duoc WiFi nha -> Tu chuyen sang che do phat WiFi (AP)!");
    WiFi.disconnect(true);
    WiFi.mode(WIFI_AP);
    WiFi.softAP(AP_SSID, AP_PASS);
    Serial.printf("[WiFi AP] SSID: %s | Pass: %s | Mo: http://%s\n",
                  AP_SSID, AP_PASS, WiFi.softAPIP().toString().c_str());
  }
#endif

  if (MDNS.begin(MDNS_HOST)) {
    MDNS.addService("http", "tcp", 80);
    MDNS.addService("ws", "tcp", 81);
  }
}

void networkTask(void* pvParameters) {
  initWiFi();

  server.on("/", HTTP_GET, []() {
    server.send_P(200, "text/html; charset=utf-8", INDEX_HTML);
  });
  server.begin();

  ws.begin();
  ws.onEvent(handleWsEvent);

  uint32_t lastSendMs = 0;
  char txBuf[128];

  for (;;) {
    server.handleClient();
    ws.loop();

    uint32_t nowMs = millis();
    if (nowMs - lastSendMs >= TELEMETRY_PERIOD_MS) {
      lastSendMs = nowMs;
      if (ws.connectedClients() > 0) {
        TelemetrySnapshot snap;
        portENTER_CRITICAL(&sharedMux);
        snap = sharedTel;
        portEXIT_CRITICAL(&sharedMux);

        int len = snprintf(txBuf, sizeof(txBuf),
                           "%lu,%.2f,%.2f,%.2f,%.2f,%.2f,%.3f,%lu,%u,%u",
                           (unsigned long)snap.t_ms,
                           snap.arm_deg,
                           snap.th_deg,
                           snap.th_raw_deg,
                           snap.pend_vel,
                           snap.innov_deg,
                           snap.action,
                           (unsigned long)snap.infer_us,
                           (unsigned)snap.state,
                           (unsigned)snap.dist_active);
        if (len > 0) ws.broadcastTXT(txBuf, (size_t)len);
      }
    }
    vTaskDelay(pdMS_TO_TICKS(2));
  }
}

// ==================== SETUP & CORE 1 CONTROL LOOP ====================
void setup() {
  Serial.begin(115200);
  delay(400);

  Wire.begin();
  Wire.setClock(400000);
  as5600.begin();

  engine.init();
  stepper = engine.stepperConnectToPin(STEP_PIN);
  if (stepper) {
    stepper->setDirectionPin(DIR_PIN);
    stepper->setEnablePin(ENABLE_PIN);
    stepper->setAutoEnable(false);
    stepper->disableOutputs();
    stepper->setSpeedInHz(MOTOR_MAX_SPEED);
    stepper->setAcceleration(MOTOR_ACCELERATION);
  }

  Serial.println("\n=== FURUTA PPO + EKF + WIFI WEBSOCKET (35 Hz) ===");
  Serial.println("De thanh lac DUNG IM O DAY 1s de hieu chuan...");
  delay(1000);
  calibrate_bottom_zero();
  reset_state();

  // Khoi chay WiFi + WebServer + WebSocket tren Core 0 de khong anh huong Core 1
  xTaskCreatePinnedToCore(networkTask, "NetTask", 8192, nullptr, 1, nullptr, 0);

  last_loop_us = micros();
}

void loop() {
  // Van giu lenh Serial du phong ('s' va 'z')
  if (Serial.available()) {
    char c = Serial.read();
    portENTER_CRITICAL(&sharedMux);
    if (c == 's' || c == 'S') {
      if (rl_enabled) sharedCmd.req_stop = true;
      else sharedCmd.req_start = true;
    } else if (c == 'z' || c == 'Z') {
      sharedCmd.req_zero = true;
    }
    portEXIT_CRITICAL(&sharedMux);
  }

  // Nhan lenh tu Core 0 (WebSocket)
  ControlCommand cmd;
  portENTER_CRITICAL(&sharedMux);
  cmd = sharedCmd;
  sharedCmd.req_start = false;
  sharedCmd.req_stop = false;
  sharedCmd.req_zero = false;
  sharedCmd.kick_dir = 0;
  sharedCmd.kick_ticks = 0;
  sharedCmd.jog_delta_rad = 0.0f;
  portEXIT_CRITICAL(&sharedMux);

  active_sine_en   = cmd.sine_en;
  active_sine_amp  = cmd.sine_amp_rad;
  active_sine_freq = cmd.sine_freq_hz;

  if (cmd.req_zero) {
    rl_enabled = false;
    if (stepper) { stepper->forceStop(); stepper->disableOutputs(); }
    calibrate_bottom_zero();
    reset_state();
    Serial.println(">>> [ZEROED]");
  } else if (cmd.req_stop) {
    rl_enabled = false;
    active_kick_ticks = 0;
    if (stepper) { stepper->forceStop(); stepper->disableOutputs(); }
    Serial.println(">>> [RL STOPPED]");
  } else if (cmd.req_start && !rl_enabled) {
    reset_state();
    rl_enabled = true;
    if (stepper) stepper->enableOutputs();
    Serial.println(">>> [RL STARTED]");
  }

  if (cmd.kick_dir != 0 && cmd.kick_ticks > 0 && rl_enabled) {
    active_kick_dir   = cmd.kick_dir;
    active_kick_mag   = cmd.kick_mag_rad;
    active_kick_ticks = cmd.kick_ticks;
  }

  // Xu ly Manual Jog khi dang IDLE
  if (!rl_enabled && fabsf(cmd.jog_delta_rad) > 1e-3f && stepper) {
    float cur_arm = MOTOR_SIGN * (float)stepper->getCurrentPosition() * STEPS_TO_RAD;
    motor_target_rad = clamp_f(cur_arm + cmd.jog_delta_rad, -MOTOR_SAFE_LIMIT_RAD, MOTOR_SAFE_LIMIT_RAD);
    stepper->enableOutputs();
    stepper->moveTo((int32_t)lroundf(MOTOR_SIGN * motor_target_rad * RAD_TO_STEPS));
  }

  // Vong dieu khien chinh xac 35 Hz
  uint32_t now_us = micros();
  if ((uint32_t)(now_us - last_loop_us) < CONTROL_PERIOD_US) return;
  float dt = (float)(now_us - last_loop_us) * 1e-6f;
  if (dt <= 0.001f || dt > 0.1f) dt = CONTROL_DT_S;
  last_loop_us = now_us;

  float arm_pos = stepper ? (MOTOR_SIGN * (float)stepper->getCurrentPosition() * STEPS_TO_RAD) : 0.0f;
  float pend_raw = read_pendulum_raw_rad();
  float theta_meas = wrap_pi(pend_raw - PI); // 0 = top, +-PI = bottom

  float arm_vel_raw = (arm_pos - prev_arm_pos) / dt;
  prev_arm_pos = arm_pos;
  prev_pend_raw = pend_raw;

  float prev_arm_vel_f = arm_vel_f;
  float alpha = dt / (VEL_EMA_RC + dt);
  arm_vel_f += alpha * (arm_vel_raw - arm_vel_f);
  float arm_accel_f = (arm_vel_f - prev_arm_vel_f) / dt;

  ekf.update(theta_meas, arm_vel_f, arm_accel_f, dt);
  float theta = ekf.th;
  pend_vel_f  = ekf.thd;

  if (rl_enabled && fabsf(arm_pos) >= MOTOR_HARD_LIMIT_RAD) {
    rl_enabled = false;
    hit_hard_limit = true;
    active_kick_ticks = 0;
    if (stepper) { stepper->forceStop(); stepper->disableOutputs(); }
    Serial.println("!!! [SAFETY STOP +-132 deg]");
  }

  uint32_t t0 = micros();
  float obs[6] = {
    clamp_f(arm_pos / ARM_LIMIT_RAD, -1.5f, 1.5f),
    sinf(theta),
    cosf(theta),
    clamp_f(arm_vel_f / MAX_ARM_VEL_RAD_S, -2.0f, 2.0f),
    clamp_f(pend_vel_f / ((fabsf(theta) < 0.45f) ? MAX_PEND_VEL_RAD_S : 24.0f), -2.0f, 2.0f),
    prev_action
  };
  float action = policy_infer(obs);
  uint32_t infer_us = micros() - t0;

  uint8_t dist_flag = 0;

  if (rl_enabled && stepper) {
    bool is_top = (fabsf(theta) < 0.60f) && (fabsf(pend_vel_f) < 21.0f);
    float delta_use = is_top ? ACTION_DELTA_RAD : SWING_DELTA_RAD;

    if (!is_top) {
      float E = 0.5f * (pend_vel_f / 12.5f) * (pend_vel_f / 12.5f) + cosf(theta);
      if (fabsf(theta) > 2.95f && fabsf(pend_vel_f) < 0.8f) {
        action = ((millis() / 40UL) % 2 == 0) ? 1.0f : -1.0f;
        delta_use = 0.3f;
      } else if (E >= SWING_ENERGY_STOP) {
        action = 0.0f;
      }
    }

    motor_target_rad = arm_pos + action * delta_use;

    // Chen nhieu tac dong luc tu giao dien Web
    if (active_kick_ticks > 0) {
      motor_target_rad = arm_pos + (float)active_kick_dir * active_kick_mag;
      active_kick_ticks--;
      dist_flag = 1;
    } else if (active_sine_en) {
      float sine_off = active_sine_amp * sinf(2.0f * PI * active_sine_freq * (now_us * 1e-6f));
      motor_target_rad += sine_off;
      dist_flag = 2;
    }

    motor_target_rad = clamp_f(motor_target_rad, -MOTOR_SAFE_LIMIT_RAD, MOTOR_SAFE_LIMIT_RAD);
    stepper->moveTo((int32_t)lroundf(MOTOR_SIGN * motor_target_rad * RAD_TO_STEPS));
    prev_action = action;
  } else {
    prev_action = 0.0f;
  }

  // Cap nhat snapshot telemetry cho Core 0
  portENTER_CRITICAL(&sharedMux);
  sharedTel.t_ms        = millis();
  sharedTel.arm_deg     = arm_pos * 180.0f / PI;
  sharedTel.th_deg      = theta * 180.0f / PI;
  sharedTel.th_raw_deg  = theta_meas * 180.0f / PI;
  sharedTel.pend_vel    = pend_vel_f;
  sharedTel.innov_deg   = ekf.last_innov * 180.0f / PI;
  sharedTel.action      = action;
  sharedTel.infer_us    = infer_us;
  sharedTel.state       = rl_enabled ? 1 : (hit_hard_limit ? 2 : 0);
  sharedTel.dist_active = dist_flag;
  portEXIT_CRITICAL(&sharedMux);
}
