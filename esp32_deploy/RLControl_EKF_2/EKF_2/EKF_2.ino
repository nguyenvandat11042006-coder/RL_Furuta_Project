// FURUTA PENDULUM - PPO SWING-UP + BALANCE + LOW-LAG STANDARDIZED EKF (ESP32 + DRV8825 + AS5600)
// Trained in NVIDIA Isaac Lab 3.0 (Heavy DR Sim-to-Real: 98.4% - 100%)
// Low-Lag Upgrade (zero impact on RL params):
//   1. FastAccelStepper forward planning reduced: 20 ms -> 5 ms
//   2. Hardware arm velocity via getCurrentSpeedInMilliHz() (no 15 Hz EMA lag)
//   3. Dual-rate loop: EKF @ 200 Hz (5 ms), PPO RL Policy @ 35 Hz (28.57 ms)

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
static const uint32_t MOTOR_MAX_SPEED    = 40000;    // Khop 5.0 rad/s luc train
static const uint32_t MOTOR_ACCELERATION = 45000;    // Khop 150 rad/s^2 luc train

static const float CONTROL_FREQUENCY_HZ  = 35.0f;    // Giu nguyen 35 Hz cho mang RL
static const uint32_t CONTROL_PERIOD_US  = 28571UL;
static const float CONTROL_DT_S          = 1.0f / CONTROL_FREQUENCY_HZ;

static const uint32_t EKF_PERIOD_US      = 5000UL;   // Chay EKF rieng o 200 Hz (5 ms) de giam tre pha
static const float EKF_DT_S              = 0.005f;

static const float ARM_LIMIT_RAD         = 2.35619449f;  // 135 deg
static const float MOTOR_SAFE_LIMIT_RAD  = 2.18166156f;  // 125 deg
static const float MOTOR_HARD_LIMIT_RAD  = 2.30383461f;  // 132 deg
static const float MAX_ARM_VEL_RAD_S     = 4.5f;
static const float MAX_PEND_VEL_RAD_S    = 50.0f;
static const float ACTION_DELTA_RAD      = 0.23f;
static const float SWING_DELTA_RAD       = 0.35f;  // Luc danh nhe nhang khi o day
static const float SWING_ENERGY_STOP     = 0.60f;  // Nguong nang luong dung bom (1.0 = vua khit dinh)

FastAccelStepperEngine engine = FastAccelStepperEngine();
FastAccelStepper* stepper = nullptr;
AS5600 as5600;

bool rl_enabled = false;
float pend_zero_rad = 0.0f, prev_arm_pos = 0.0f, prev_pend_raw = 0.0f;
float arm_vel_f = 0.0f, pend_vel_f = 0.0f;
float prev_action = 0.0f, motor_target_rad = 0.0f;
uint32_t last_loop_us = 0, last_ekf_us = 0, print_counter = 0;

static inline float wrap_pi(float a) {
  while (a > PI)  a -= 2.0f * PI;
  while (a < -PI) a += 2.0f * PI;
  return a;
}

// ==================== PHYSICS-BASED EKF (CHUAN HOA) ====================
struct FurutaEKF {
  // Hang so vat ly tu SysID (theta = 0 tai dinh, +-PI tai day)
  const float alpha_g = 156.74f;  // m_p * g * l_p / J_p
  const float alpha_d = 0.214f;   // b_p / J_p
  const float alpha_c = 0.815f;   // m_p * l_p^2 / J_p
  const float alpha_u = -1.039f;     // -1.039f (tat de tranh tre pha / nhieu dao ham bac 2)

  // Tham so Tuning (giu nguyen theo ket qua EKF_Test_Plotter.ino)
  float q_accel = 120.0f;          // Mat do nhieu gia toc goc ((rad/s^2)^2 / Hz)
  float R_th    = 3e-5f;          // Phuong sai nhieu AS5600 (rad^2)

  float th  = 0.0f;               // Goc sau loc (rad)
  float thd = 0.0f;               // Van toc goc sau loc (rad/s)
  float last_innov = 0.0f;        // Innovation gan nhat (rad)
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
    // Bao ve dau vao: kep gia toc tay don trong gioi han vat ly
    phi_dd = clamp_f(phi_dd, -180.0f, 180.0f);

    // 1. NHIP DU DOAN (RK2 / Heun: 2 buoc con o 200 Hz => dt_s = 2.5 ms)
    const int N_SUB = (dt > 0.012f) ? 4 : 2;
    float dt_s  = dt / (float)N_SUB;
    float dt_s2 = dt_s * dt_s;
    float dt_s3 = dt_s2 * dt_s;

    // Ma tran nhieu qua trinh roi rac CWNA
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

      // Ma tran Jacobian cuc bo tinh tai th_old
      float A21 = alpha_g * cosf(th_old)
                + alpha_c * cosf(2.0f * th_old) * (phi_d * phi_d)
                + alpha_u * sinf(th_old) * phi_dd;
      float F00 = 1.0f,       F01 = dt_s;
      float F10 = A21 * dt_s, F11 = 1.0f - alpha_d * dt_s;

      // P^- = F * P * F^T + Q_d
      float FP00 = F00 * P[0][0] + F01 * P[1][0];
      float FP01 = F00 * P[0][1] + F01 * P[1][1];
      float FP10 = F10 * P[0][0] + F11 * P[1][0];
      float FP11 = F10 * P[0][1] + F11 * P[1][1];

      P[0][0] = FP00 * F00 + FP01 * F01 + Q00;
      P[0][1] = FP00 * F10 + FP01 * F11 + Q01;
      P[1][0] = P[0][1];
      P[1][1] = FP10 * F10 + FP11 * F11 + Q11;
    }

    // 2. NHIP CAP NHAT (Joseph Form + boc goc Innovation)
    float y = wrap_pi(z_theta - th);
    last_innov = y;

    float S = P[0][0] + R_th;
    if (S < 1e-9f) S = 1e-9f;
    float K0 = P[0][0] / S;
    float K1 = P[1][0] / S;

    th  = wrap_pi(th + K0 * y);
    thd = thd + K1 * y;

    // P = (I - K*H) * P^- * (I - K*H)^T + K * R * K^T  voi H = [1, 0]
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
// =======================================================================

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
  ekf.reset(wrap_pi(prev_pend_raw - PI));
  uint32_t now_us = micros();
  last_ekf_us = now_us;
  last_loop_us = now_us;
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
    stepper->setForwardPlanningTimeInMs(5);  // Giam tre hang doi phat xung tu 20 ms xuong 5 ms
  }

  Serial.println("\n=== FURUTA PPO (35 Hz) + LOW-LAG EKF (200 Hz) ===");
  Serial.println("De thanh lac DUNG IM O DAY 1s de hieu chuan...");
  delay(1000);
  calibrate_bottom_zero();
  reset_state();
  Serial.println("[OK] Gui 's' de BAT/TAT RL, 'z' de Zero lai.\n");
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

  // ==================== 1. VONG EKF TOC DO CAO (200 Hz / 5 ms) ====================
  if ((uint32_t)(now_us - last_ekf_us) >= EKF_PERIOD_US) {
    float dt_ekf = (float)(now_us - last_ekf_us) * 1e-6f;
    if (dt_ekf <= 0.0005f || dt_ekf > 0.1f) dt_ekf = EKF_DT_S;
    last_ekf_us = now_us;

    float pend_raw = read_pendulum_raw_rad();
    float theta_meas = wrap_pi(pend_raw - PI);  // 0 = top, +-PI = bottom
    prev_pend_raw = pend_raw;

    // Doc thang van toc tay don tu bo sinh xung phan cung (khong tre pha EMA)
    float prev_arm_vel_f = arm_vel_f;
    arm_vel_f = stepper ? (MOTOR_SIGN * ((float)stepper->getCurrentSpeedInMilliHz() * 0.001f) * STEPS_TO_RAD) : 0.0f;
    float arm_accel_f = (arm_vel_f - prev_arm_vel_f) / dt_ekf;

    // Cap nhat EKF lien tuc o 200 Hz de cat giam tre pha van toc con lac
    ekf.update(theta_meas, arm_vel_f, arm_accel_f, dt_ekf);
  }

  // ==================== 2. VONG DIEU KHIEN RL (GIU NGUYEN 35 Hz) ====================
  if ((uint32_t)(now_us - last_loop_us) < CONTROL_PERIOD_US) return;
  last_loop_us = now_us;

  float arm_pos = stepper ? (MOTOR_SIGN * (float)stepper->getCurrentPosition() * STEPS_TO_RAD) : 0.0f;
  prev_arm_pos = arm_pos;

  float theta = ekf.th;
  pend_vel_f  = ekf.thd;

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
    clamp_f(pend_vel_f / ((fabsf(theta) < 0.45f) ? MAX_PEND_VEL_RAD_S : 24.0f), -2.0f, 2.0f),
    prev_action
  };
  float action = policy_infer(obs);
  uint32_t infer_us = micros() - t0;

  if (rl_enabled && stepper) {
    bool is_top = (fabsf(theta) < 0.65f) && (fabsf(pend_vel_f) < 22.0f);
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
    Serial.printf("[%s] arm=%+6.1f | th=%+6.1f | pv=%+6.1f | inn=%+5.2f | act=%+5.2f | %lu us\n",
                  rl_enabled ? "RUN " : "IDLE",
                  arm_pos * 180.0f / PI,
                  theta * 180.0f / PI,
                  pend_vel_f,
                  ekf.last_innov * 180.0f / PI,
                  action,
                  (unsigned long)infer_us);
  }
}