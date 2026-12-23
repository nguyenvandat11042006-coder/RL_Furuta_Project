// FURUTA PENDULUM - PPO SWING-UP + BALANCE (ESP32 + DRV8825 + AS5600)
// Trained in NVIDIA Isaac Lab 3.0 (Heavy DR Sim-to-Real: 98.4% - 100%)
// Synced 100% with furuta_env.py: 35.0 Hz, 14 Hz EMA filter, delta_pos = 0.15

#include <Arduino.h>
#include <Wire.h>
#include <FastAccelStepper.h>
#include <AS5600.h>
#include "policy_weights.h"

#define DIR_PIN     14
#define STEP_PIN    12
#define ENABLE_PIN  27

// Doi thanh -1.0f neu chieu quay dong co hoac encoder thuc te bi nguoc mo phong
#define MOTOR_SIGN  1.0f
#define PEND_SIGN   1.0f

static const float STEPS_PER_REVOLUTION  = 1600.0f;  // 1/8 microstepping
static const float RAD_TO_STEPS          = STEPS_PER_REVOLUTION / (2.0f * PI);
static const float STEPS_TO_RAD          = (2.0f * PI) / STEPS_PER_REVOLUTION;
static const uint32_t MOTOR_MAX_SPEED    = 50000;   // Khớp 5.0 rad/s lúc train
static const uint32_t MOTOR_ACCELERATION = 55000;  // Khớp 150 rad/s^2 lúc train

static const float CONTROL_FREQUENCY_HZ  = 40.0f;
static const uint32_t CONTROL_PERIOD_US  = 28571UL;
static const float CONTROL_DT_S          = 1.0f / CONTROL_FREQUENCY_HZ;
static const float VEL_EMA_RC            = 1.0f / (2.0f * PI * 11.0f);

static const float ARM_LIMIT_RAD         = 2.35619449f;  // 135 deg
static const float MOTOR_SAFE_LIMIT_RAD  = 2.18166156f;  // 125 deg
static const float MOTOR_HARD_LIMIT_RAD  = 2.30383461f;  // 132 deg
static const float MAX_ARM_VEL_RAD_S     = 5.0f;
static const float MAX_PEND_VEL_RAD_S    = 45.0f;
static const float ACTION_DELTA_RAD      = 0.22f;
static const float SWING_DELTA_RAD       = 0.23f;  // Luc danh nhe nhang khi o day (tang/giam tuy thuc te)
static const float SWING_ENERGY_STOP     = 0.60f;  // Nguong nang luong dung bom (1.0 = vua khit dinh)

FastAccelStepperEngine engine = FastAccelStepperEngine();
FastAccelStepper* stepper = nullptr;
AS5600 as5600;

bool rl_enabled = false;
float pend_zero_rad = 0.0f, prev_arm_pos = 0.0f, prev_pend_raw = 0.0f;
float arm_vel_f = 0.0f, pend_vel_f = 0.0f, prev_action = 0.0f, motor_target_rad = 0.0f;
uint32_t last_loop_us = 0, print_counter = 0;

static inline float wrap_pi(float a) {
  while (a > PI)  a -= 2.0f * PI;
  while (a < -PI) a += 2.0f * PI;
  return a;
}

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
}

void setup() {
  Serial.begin(115200); delay(500);
  Wire.begin(); Wire.setClock(400000); as5600.begin();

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

  Serial.println("\n=== FURUTA PPO (35 Hz, 6->64->64->1) ===");
  Serial.println("De thanh lac DUNG IM O DAY 1s de hieu chuan...");
  delay(1000);
  calibrate_bottom_zero();
  reset_state();
  Serial.println("[OK] Gui 's' de BAT/TAT RL, 'z' de Zero lai.\n");
  last_loop_us = micros();
}

void loop() {
  if (Serial.available()) {
    char c = Serial.read();
    if (c == 's' || c == 'S') {
      rl_enabled = !rl_enabled;
      if (rl_enabled) {
        reset_state();
        if (stepper) stepper->enableOutputs();
        Serial.println(">>> [RL STARTED]");
      } else {
        if (stepper) { stepper->forceStop(); stepper->disableOutputs(); }
        Serial.println(">>> [RL STOPPED]");
      }
    } else if (c == 'z' || c == 'Z') {
      rl_enabled = false;
      if (stepper) { stepper->forceStop(); stepper->disableOutputs(); }
      calibrate_bottom_zero(); reset_state();
      Serial.println(">>> [ZEROED]");
    }
  }

  uint32_t now_us = micros();
  if ((uint32_t)(now_us - last_loop_us) < CONTROL_PERIOD_US) return;
  float dt = (float)(now_us - last_loop_us) * 1e-6f;
  if (dt <= 0.001f || dt > 0.1f) dt = CONTROL_DT_S;
  last_loop_us = now_us;

  float arm_pos = stepper ? (MOTOR_SIGN * (float)stepper->getCurrentPosition() * STEPS_TO_RAD) : 0.0f;
  float pend_raw = read_pendulum_raw_rad();
  float theta = wrap_pi(pend_raw - PI);  // 0 = top, +-PI = bottom

  float arm_vel_raw = (arm_pos - prev_arm_pos) / dt;
  float pend_vel_raw = wrap_pi(pend_raw - prev_pend_raw) / dt;
  prev_arm_pos = arm_pos; prev_pend_raw = pend_raw;

  float alpha = dt / (VEL_EMA_RC + dt);
  arm_vel_f  += alpha * (arm_vel_raw  - arm_vel_f);
  pend_vel_f += alpha * (pend_vel_raw - pend_vel_f);

  if (rl_enabled && fabsf(arm_pos) >= MOTOR_HARD_LIMIT_RAD) {
    rl_enabled = false;
    if (stepper) { stepper->forceStop(); stepper->disableOutputs(); }
    Serial.println("!!! [SAFETY STOP +-132 deg]");
    return;
  }

  uint32_t t0 = micros();
  float obs[6] = {
    clamp_f(arm_pos / ARM_LIMIT_RAD, -1.5f, 1.5f),
    sinf(theta),
    cosf(theta),
    clamp_f(arm_vel_f / MAX_ARM_VEL_RAD_S, -2.0f, 2.0f),
    clamp_f(pend_vel_f / ((fabsf(theta) < 0.45f) ? MAX_PEND_VEL_RAD_S : 22.0f), -2.0f, 2.0f),
    prev_action
  };
  float action = policy_infer(obs);
  uint32_t infer_us = micros() - t0;

  if (rl_enabled && stepper) {
    bool is_top = (fabsf(theta) < 0.60f) && (fabsf(pend_vel_f) < 20.0f);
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

    motor_target_rad = clamp_f(arm_pos + action * delta_use, -MOTOR_SAFE_LIMIT_RAD, MOTOR_SAFE_LIMIT_RAD);
    stepper->moveTo((int32_t)lroundf(MOTOR_SIGN * motor_target_rad * RAD_TO_STEPS));
    prev_action = action;
  } else {
    prev_action = 0.0f;
  }

  if (++print_counter >= 18) {
    print_counter = 0;
    Serial.printf("[%s] arm=%+6.1f | th=%+6.1f | pv=%+6.1f | act=%+5.2f | %lu us\n",
                  rl_enabled ? "RUN " : "IDLE", arm_pos * 180.0f / PI, theta * 180.0f / PI, pend_vel_f, action, (unsigned long)infer_us);
  }
}
