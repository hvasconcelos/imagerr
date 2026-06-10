#pragma once

// Vendored from mlxforge src/core/logging.h; upstream fixes must be ported
// manually.
//
// Thin wrapper over spdlog so call sites stay terse and initialization lives in
// one place. Use the `imagerr::log::{debug,info,warn,error}` free functions with
// fmt-style `{}` placeholders, e.g. `log::info("serving on :{}", port)`.
//
// Verbosity and output are controlled by environment variables (read once by
// init(), matching the IMAGERR_* convention used elsewhere):
//
//   IMAGERR_LOG_LEVEL    trace|debug|info|warn|error|critical|off  (default: info)
//   IMAGERR_LOG_FILE     path; if set, also append logs to this file (console stays on)
//   IMAGERR_LOG_PATTERN  spdlog pattern string (default: "[%D %H:%M:%S.%e] [%^%l%$] %v")

#include <spdlog/spdlog.h>

namespace imagerr {
namespace log {

/// @brief Configure the default logger from the IMAGERR_LOG_* environment
///        variables. Idempotent and thread-safe: the first call installs the
///        sinks; later calls are no-ops. Logging before init() still works via
///        spdlog's built-in default logger.
void init();

// Re-export spdlog's fmt-style free functions under imagerr::log so call sites
// read `log::info("msg {}", x)`. These route to the default logger set by init().
using spdlog::debug;
using spdlog::error;
using spdlog::info;
using spdlog::warn;

}  // namespace log
}  // namespace imagerr
