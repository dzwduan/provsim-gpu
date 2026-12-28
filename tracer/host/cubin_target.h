#ifndef NVARCHSIM_TRACER_CUBIN_TARGET_H
#define NVARCHSIM_TRACER_CUBIN_TARGET_H

#include <cstddef>
#include <cstdint>
#include <string>

#include "support/status.h"

// Reading the target out of a module's own image, spec-02 section 10.
//
// The target is not a tool option and is not the device's. DR-0024 records that
// cuBLASLt 12.8 ships 477 sm_80 ELF images against 247 sm_89, and that the
// sm_89 ones carry only FP8, so a 4090 D running a half-precision GEMM is
// executing sm_80 SASS through forward compatibility. A tool that chose its
// decode table from the device would decode those modules with the wrong table
// on a machine where nothing about the configuration looks wrong. So the value
// comes from EF_CUDA_SM in the cubin's ELF e_flags, per module.
//
// What the tool does with the value is section 10's other half and is not this
// file's: a module whose target has no decoder table compiled in fails with
// NVTRC-E-DECODER-UNAVAILABLE before any record is written, and a second module
// whose target differs from the first fails with NVTRC-E-TARGET-MISMATCH naming
// both. Both live in the tool, because both are statements about a process and
// this file reads one image.

namespace nvarchsim {
namespace tracer {

// EM_CUDA. NVIDIA's cubins carry it in e_machine, and checking it is what
// distinguishes "this is not a cubin" from "this cubin is for another target".
inline constexpr std::uint16_t kElfMachineCuda = 190;

// Supported EF_CUDA_SM values. Container identifiers enumerate decoder
// contracts and are therefore mapped explicitly rather than cast.
inline constexpr std::uint32_t kSmVersionSm80 = 80;
inline constexpr std::uint32_t kSmVersionSm89 = 89;
inline constexpr std::uint32_t kSmVersionSm120 = 120;

// The compute capability in EF_CUDA_SM, so 89 for sm_89. CUDA ELF ABI 7 and 8
// place that field differently; the ELF ABI byte selects the layout. Reads the
// header only because the section table has nothing this needs.
support::Status read_cubin_target(const std::uint8_t* image, std::size_t length,
                                  std::uint32_t* sm_version_out);

support::Status read_cubin_target_file(const std::string& path, std::uint32_t* sm_version_out);

// The container's target identifier for a compute capability, or
// NVTRC-E-DECODER-UNAVAILABLE naming the capability when this project has no
// table for it. spec-02 section 10 requires the run to stop here, at
// instrumentation time rather than at flush time: a tool that discovered the
// missing table at flush would already hold records it cannot describe.
support::Status container_target_id(std::uint32_t sm_version, std::uint32_t* target_id_out);

}  // namespace tracer
}  // namespace nvarchsim

#endif  // NVARCHSIM_TRACER_CUBIN_TARGET_H
