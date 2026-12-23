// FURUTA PENDULUM - PPO SWING-UP + BALANCE + STANDARDIZED EKF (ESP32 + DRV8825 + AS5600)
// Trained in NVIDIA Isaac Lab 3.0 (Heavy DR Sim-to-Real: 98.4% - 100%)
// Upgraded EKF: Joseph Form, CWNA Q matrix, pre-step Jacobian, filtered arm_accel_f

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

static const float CONTROL_FREQUENCY_HZ  = 35.0f;    // Khop CONTROL_PERIOD_US = 28571 us
static const uint32_t CONTROL_PERIOD_US  = 28571UL;
static const float CONTROL_DT_S          = 1.0f / CONTROL_FREQUENCY_HZ;
static const float VEL_EMA_RC            = 1.0f / (2.0f * PI * 15.0f);

static const float ARM_LIMIT_RAD         = 2.35619449f;  // 135 deg
static const float MOTOR_SAFE_LIMIT_RAD  = 2.18166156f;  // 125 deg
static const float MOTOR_HARD_LIMIT_RAD  = 2.30383461f;  // 132 deg
static const float MAX_ARM_VEL_RAD_S     = 5.0f;
static const float MAX_PEND_VEL_RAD_S    = 45.0f;
static const float ACTION_DELTA_RAD      = 0.35f;
static const float SWING_DELTA_RAD       = 0.35f;  // Luc danh nhe nhang khi o day
static const float SWING_ENERGY_STOP     = 0.60f;  // Nguong nang luong dung bom (1.0 = vua khit dinh)

FastAccelStepperEngine engine = FastAccelStepperEngine();
FastAccelStepper* stepper = nullptr;
AS5600 as5600;

bool rl_enabled = false;
float pend_zero_rad = 0.0f, prev_arm_pos = 0.0f, prev_pend_raw = 0.0f;
float arm_vel_f = 0.0f, pend_vel_f = 0.0f;
float prev_action = 0.0f, motor_target_rad = 0.0f;
uint32_t last_loop_us = 0, print_counter = 0;

static inline float wrap_pi(float a) {
  while (a > PI)  a -= 2.0f * PI;
  while (a < -PI) a += 2.0f * PI;
  return a;
}

// ==================== PHYSICS-BASED 3-STATE EKF [theta, theta_dot, d] ====================
struct FurutaEKF {
  // Hang so vat ly tu SysID (theta = 0 tai dinh, +-PI tai day)
  const float alpha_g = 156.74f;  // m_p * g * l_p / J_p
  const float alpha_d = 0.214f;   // b_p / J_p
  const float alpha_c = 0.815f;   // m_p * l_p^2 / J_p
  const float alpha_u = -1.039f;     // Doi thanh -1.039f sau khi verify lai Kick Test

  // Tham so Tuning (diem khoi dau de test tren EKF_Test_Plotter)
  float q_accel = 35.0f;          // Nhieu gia toc nhanh ((rad/s^2)^2 / Hz)
  float q_dist  = 40.0f;          // Toc do troi cua nhieu gop d ((rad/s^3)^2 / Hz)
  float R_th    = 5e-5f;          // Phuong sai nhieu AS5600 (rad^2)
  float d_max   = 60.0f;          // Gioi han gia toc nhieu gop (rad/s^2) chong windup

  // Trang thai uoc luong
  float th  = 0.0f;               // Goc sau loc (rad)
  float thd = 0.0f;               // Van toc goc sau loc (rad/s)
  float d   = 0.0f;               // Gia toc nhieu gop uoc luong (rad/s^2)

  // Tin hieu chan doan
  float last_innov = 0.0f;        // Innovation y = wrap_pi(z - th^-) (rad)
  float last_nis   = 0.0f;        // NIS = y^2 / S (ly tuong trung binh ~1)
  float P[3][3];

  void reset(float init_theta) {
    th  = wrap_pi(init_theta);
    thd = 0.0f;
    d   = 0.0f;
    last_innov = 0.0f;
    last_nis   = 0.0f;
    for (int i = 0; i < 3; ++i)
      for (int j = 0; j < 3; ++j)
        P[i][j] = 0.0f;
    P[0][0] = 0.01f;              // ~ (0.1 rad)^2
    P[1][1] = 1.0f;               // ~ (1 rad/s)^2
    P[2][2] = 10.0f;              // ~ (3.16 rad/s^2)^2
  }

  float pend_accel(float t, float td, float dist, float phi_d, float phi_dd) const {
    return alpha_g * sinf(t)
         - alpha_d * td
         + alpha_c * sinf(t) * cosf(t) * (phi_d * phi_d)
         - alpha_u * cosf(t) * phi_dd
         + dist;
  }

  void update(float z_theta, float phi_d, float phi_dd, float dt) {
    // Bao ve dau vao: kep gia toc tay don trong gioi han vat ly
    phi_dd = clamp_f(phi_dd, -180.0f, 180.0f);

    // 1. NHIP DU DOAN (4 buoc con RK2 / Heun o 35 Hz)
    const int N_SUB = 4;
    float h  = dt / (float)N_SUB;
    float h2 = h * h;
    float h3 = h2 * h;
    float h4 = h3 * h;
    float h5 = h4 * h;

    // Ma tran nhieu qua trinh roi rac Q_d (tich phan giai tich)
    float Q00 = q_accel * (h3 / 3.0f) + q_dist * (h5 / 20.0f) + 1e-6f * h;
    float Q01 = q_accel * (h2 * 0.5f) + q_dist * (h4 / 8.0f);
    float Q02 = q_dist  * (h3 / 6.0f);
    float Q11 = q_accel * h           + q_dist * (h3 / 3.0f);
    float Q12 = q_dist  * (h2 * 0.5f);
    float Q22 = q_dist  * h;

    for (int i = 0; i < N_SUB; ++i) {
      float th_old = th;

      // RK2 (Heun) cho trang thai [th, thd, d]
      float k1_th  = thd;
      float k1_thd = pend_accel(th, thd, d, phi_d, phi_dd);
      float th_m   = th  + k1_th  * h;
      float thd_m  = thd + k1_thd * h;
      float k2_th  = thd_m;
      float k2_thd = pend_accel(th_m, thd_m, d, phi_d, phi_dd);

      th  = wrap_pi(th + 0.5f * (k1_th + k2_th) * h);
      thd = thd + 0.5f * (k1_thd + k2_thd) * h;
      // d giu nguyen trong nhip du doan (random walk)

      // Jacobian bac 2: F = I + A_c*h + 0.5*A_c^2*h^2 tinh tai th_old
      float A21 = alpha_g * cosf(th_old)
                + alpha_c * cosf(2.0f * th_old) * (phi_d * phi_d)
                + alpha_u * sinf(th_old) * phi_dd;
      float half_h2 = 0.5f * h2;
      float ad_h    = alpha_d * h;

      float F[3][3] = {
        { 1.0f + A21 * half_h2,
          h - alpha_d * half_h2,
          half_h2 },
        { A21 * (h - alpha_d * half_h2),
          1.0f - ad_h + (A21 + alpha_d * alpha_d) * half_h2,
          h - alpha_d * half_h2 },
        { 0.0f, 0.0f, 1.0f }
      };

      // FP = F * P
      float FP[3][3];
      for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
          FP[r][c] = F[r][0] * P[0][c]
                   + F[r][1] * P[1][c]
                   + F[r][2] * P[2][c];
        }
      }

      // P^- = FP * F^T + Q_d (tinh tam giac tren roi doi xung)
      for (int r = 0; r < 3; ++r) {
        for (int c = r; c < 3; ++c) {
          P[r][c] = FP[r][0] * F[c][0]
                  + FP[r][1] * F[c][1]
                  + FP[r][2] * F[c][2];
        }
      }
      P[0][0] += Q00; P[0][1] += Q01; P[0][2] += Q02;
      P[1][1] += Q11; P[1][2] += Q12;
      P[2][2] += Q22;

      P[1][0] = P[0][1];
      P[2][0] = P[0][2];
      P[2][1] = P[1][2];
    }

    // 2. NHIP CAP NHAT (Joseph Form + boc goc Innovation)
    float y = wrap_pi(z_theta - th);
    last_innov = y;

    float S = P[0][0] + R_th;
    if (S < 1e-9f) S = 1e-9f;
    last_nis = (y * y) / S;

    float K0 = P[0][0] / S;
    float K1 = P[1][0] / S;
    float K2 = P[2][0] / S;

    th  = wrap_pi(th + K0 * y);
    thd = thd + K1 * y;
    d   = clamp_f(d + K2 * y, -d_max, d_max);

    // M = (I - K*H) * P^- voi H = [1, 0, 0]
    float a = 1.0f - K0;
    float b = -K1;
    float c = -K2;

    float M00 = a * P[0][0];
    float M01 = a * P[0][1];
    float M02 = a * P[0][2];

    float M10 = b * P[0][0] + P[1][0];
    float M11 = b * P[0][1] + P[1][1];
    float M12 = b * P[0][2] + P[1][2];

    float M20 = c * P[0][0] + P[2][0];
    float M21 = c * P[0][1] + P[2][1];
    float M22 = c * P[0][2] + P[2][2];

    // P^+ = M * (I - K*H)^T + K * R_th * K^T
    P[0][0] = M00 * a + K0 * K0 * R_th;
    P[0][1] = M00 * b + M01 + K0 * K1 * R_th;
    P[0][2] = M00 * c + M02 + K0 * K2 * R_th;
    P[1][1] = M10 * b + M11 + K1 * K1 * R_th;
    P[1][2] = M10 * c + M12 + K1 * K2 * R_th;
    P[2][2] = M20 * c + M22 + K2 * K2 * R_th;

    P[1][0] = P[0][1];
    P[2][0] = P[0][2];
    P[2][1] = P[1][2];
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

  Serial.println("\n=== FURUTA PPO + STANDARDIZED EKF (35 Hz, 6->64->64->1) ===");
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
  float theta_meas = wrap_pi(pend_raw - PI);  // 0 = top, +-PI = bottom

  // Tinh van toc va gia toc tay don sach (khu nhieu dao ham bac 2)
  float arm_vel_raw = (arm_pos - prev_arm_pos) / dt;
  prev_arm_pos = arm_pos;
  prev_pend_raw = pend_raw;

  float prev_arm_vel_f = arm_vel_f;
  float alpha = dt / (VEL_EMA_RC + dt);
  arm_vel_f += alpha * (arm_vel_raw - arm_vel_f);
  float arm_accel_f = (arm_vel_f - prev_arm_vel_f) / dt;

  // Chay EKF chuan hoa de uoc luong goc sach va van toc goc khong tre pha
  ekf.update(theta_meas, arm_vel_f, arm_accel_f, dt);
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