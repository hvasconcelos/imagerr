// Scheduler: closed-form checks + exact gate vs the diffusers fixtures.
#include <doctest/doctest.h>

#include <cmath>
#include <fstream>

#include "scheduler/flow_match.h"
#include "support/reference.h"

using namespace imagerr;

namespace {
SchedulerConfig klein_scheduler_config() {
  SchedulerConfig c;
  c.base_image_seq_len = 256;
  c.base_shift = 0.5f;
  c.max_image_seq_len = 4096;
  c.max_shift = 1.15f;
  c.num_train_timesteps = 1000;
  c.shift = 3.0f;
  c.time_shift_type = "exponential";
  c.use_dynamic_shifting = true;
  return c;
}
}  // namespace

TEST_CASE("scheduler: empirical mu matches the pipeline formula") {
  // Hand-computed from the pinned constants for 256 tokens (256x256), 4 steps.
  const double a1 = 8.73809524e-05, b1 = 1.89833333;
  const double a2 = 0.00016927, b2 = 0.45666666;
  const double m_200 = a2 * 256 + b2, m_10 = a1 * 256 + b1;
  const double a = (m_200 - m_10) / 190.0, b = m_200 - 200.0 * a;
  CHECK(compute_empirical_mu(256, 4) == doctest::Approx(a * 4 + b).epsilon(1e-6));
  // The >4300-token branch is purely linear in seq len.
  CHECK(compute_empirical_mu(5000, 4) == doctest::Approx(a2 * 5000 + b2).epsilon(1e-6));
}

TEST_CASE("scheduler: schedule shape and endpoints") {
  auto s = make_schedule(4, 256, klein_scheduler_config());
  CHECK(s.sigmas.size() == 5);
  CHECK(s.timesteps.size() == 4);
  CHECK(s.sigmas.back() == 0.0f);
  // sigma_0 comes from linspace start 1.0: exp shift maps 1 -> 1.
  CHECK(s.sigmas[0] == doctest::Approx(1.0f));
  CHECK(s.timesteps[0] == doctest::Approx(1000.0f));
  // Monotonically decreasing.
  for (size_t i = 0; i + 1 < s.sigmas.size(); ++i) CHECK(s.sigmas[i] > s.sigmas[i + 1]);
  // dt() is the Euler factor.
  CHECK(s.dt(0) == doctest::Approx(s.sigmas[1] - s.sigmas[0]));
}

TEST_CASE("scheduler: matches the diffusers fixtures exactly (self-skips)") {
  if (!std::ifstream(imagerr::test::ref_path("sigmas.npy")).good()) return;

  // The fixture run: 256x256 -> 16x16 = 256 image tokens, 4 steps.
  auto s = make_schedule(4, 256, klein_scheduler_config());

  auto expected_sigmas = imagerr::test::load_npy("sigmas.npy");
  auto expected_timesteps = imagerr::test::load_npy("timesteps.npy");

  REQUIRE(static_cast<size_t>(expected_sigmas.size()) == s.sigmas.size());
  REQUIRE(static_cast<size_t>(expected_timesteps.size()) == s.timesteps.size());

  namespace mx = mlx::core;
  mx::array actual_sigmas(s.sigmas.data(), {static_cast<int>(s.sigmas.size())});
  mx::array actual_timesteps(s.timesteps.data(), {static_cast<int>(s.timesteps.size())});
  // fp32 pure math: tight tolerance.
  imagerr::test::assert_close(actual_sigmas, expected_sigmas, 1e-6f, 1e-6f);
  imagerr::test::assert_close(actual_timesteps, expected_timesteps, 1e-6f, 1e-3f);
}
