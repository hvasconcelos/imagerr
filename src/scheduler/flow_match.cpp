#include "scheduler/flow_match.h"

#include <cmath>
#include <stdexcept>

namespace imagerr {

float compute_empirical_mu(int image_seq_len, int num_steps) {
  // Constants verbatim from pipeline_flux2_klein.py (pinned SHA).
  const double a1 = 8.73809524e-05, b1 = 1.89833333;
  const double a2 = 0.00016927, b2 = 0.45666666;

  if (image_seq_len > 4300) {
    return static_cast<float>(a2 * image_seq_len + b2);
  }

  const double m_200 = a2 * image_seq_len + b2;
  const double m_10 = a1 * image_seq_len + b1;

  const double a = (m_200 - m_10) / 190.0;
  const double b = m_200 - 200.0 * a;
  return static_cast<float>(a * num_steps + b);
}

Schedule make_schedule(int num_steps, int image_seq_len, const SchedulerConfig& cfg) {
  if (num_steps < 1) throw std::runtime_error("scheduler: num_steps must be >= 1");
  if (cfg.use_dynamic_shifting && cfg.time_shift_type != "exponential") {
    throw std::runtime_error("scheduler: unsupported time_shift_type '" + cfg.time_shift_type +
                             "'");
  }

  Schedule s;
  s.mu = compute_empirical_mu(image_seq_len, num_steps);

  // The pipeline seeds set_timesteps with sigmas = linspace(1.0, 1/n, n)
  // (computed in float64 by numpy, then shifted). Match that precision before
  // the final float32 store.
  s.sigmas.reserve(num_steps + 1);
  s.timesteps.reserve(num_steps);
  const double n = static_cast<double>(num_steps);
  for (int i = 0; i < num_steps; ++i) {
    const double frac =
        num_steps == 1 ? 1.0 : 1.0 + (1.0 / n - 1.0) * (static_cast<double>(i) / (n - 1.0));
    double sigma = frac;
    if (cfg.use_dynamic_shifting) {
      // _time_shift_exponential with shift exponent 1.0.
      const double e_mu = std::exp(static_cast<double>(s.mu));
      sigma = e_mu / (e_mu + (1.0 / sigma - 1.0));
    } else {
      sigma = cfg.shift * sigma / (1.0 + (cfg.shift - 1.0) * sigma);
    }
    s.sigmas.push_back(static_cast<float>(sigma));
    s.timesteps.push_back(static_cast<float>(sigma * cfg.num_train_timesteps));
  }
  s.sigmas.push_back(0.0f);  // terminal
  return s;
}

}  // namespace imagerr
