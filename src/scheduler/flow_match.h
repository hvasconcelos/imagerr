// FlowMatchEulerDiscreteScheduler, the klein subset: linspace sigmas,
// exponential dynamic shifting with the pipeline's empirical mu, terminal 0.
// Ports diffusers scheduling_flow_match_euler_discrete.py and the
// compute_empirical_mu from pipeline_flux2_klein.py (pinned SHA in
// reference/README.md). Pure float math — gated exactly against
// sigmas/timesteps/mu fixtures.
#pragma once

#include <vector>

#include "core/config.h"

namespace imagerr {

struct Schedule {
  std::vector<float> sigmas;     // num_steps + 1 (terminal 0.0 appended)
  std::vector<float> timesteps;  // num_steps (sigma * num_train_timesteps)
  float mu = 0.0f;

  // Euler step factor for step i: x_{i+1} = x_i + (sigmas[i+1] - sigmas[i]) * v.
  // The pipeline upcasts the sample to fp32 for this update, then casts back.
  float dt(int i) const { return sigmas[i + 1] - sigmas[i]; }
};

// The klein pipeline's empirical mu (pipeline_flux2_klein.py compute_empirical_mu):
// piecewise-linear in image_seq_len, interpolated over num_steps below the
// 4300-token branch.
float compute_empirical_mu(int image_seq_len, int num_steps);

// Build the denoising schedule: sigmas = linspace(1, 1/n, n), exponentially
// shifted by mu (use_dynamic_shifting) or statically by cfg.shift otherwise.
Schedule make_schedule(int num_steps, int image_seq_len, const SchedulerConfig& cfg);

}  // namespace imagerr
