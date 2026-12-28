#include "tracer/host/cubin_target.h"

#include <cstdio>
#include <vector>

#include "support/diagnostic.h"
#include "trace/target.h"

namespace nvarchsim {
namespace tracer {

namespace {

// ELF64 header offsets, which is the only part of a cubin this reads.
constexpr std::size_t kIdentBytes = 16;
constexpr std::size_t kOffsetMachine = 18;
constexpr std::size_t kOffsetFlags = 48;
constexpr std::size_t kHeaderBytes = 52;  // through e_flags
constexpr std::size_t kIdentClass = 4;
constexpr std::size_t kIdentData = 5;
constexpr std::size_t kIdentAbiVersion = 8;
constexpr std::uint8_t kClass64 = 2;
constexpr std::uint8_t kDataLittleEndian = 1;
constexpr std::uint8_t kCudaElfAbiV8 = 8;

std::uint16_t load_u16(const std::uint8_t* at) {
  return static_cast<std::uint16_t>(at[0]) | static_cast<std::uint16_t>(at[1] << 8);
}

std::uint32_t load_u32(const std::uint8_t* at) {
  return static_cast<std::uint32_t>(at[0]) | (static_cast<std::uint32_t>(at[1]) << 8) |
         (static_cast<std::uint32_t>(at[2]) << 16) | (static_cast<std::uint32_t>(at[3]) << 24);
}

}  // namespace

support::Status read_cubin_target(const std::uint8_t* image, std::size_t length,
                                  std::uint32_t* sm_version_out) {
  if (image == nullptr || length < kHeaderBytes) {
    return support::Status::error(support::diagnostic_id::kFileUnreadable,
                                  "a cubin image of " + std::to_string(length) +
                                      " bytes is shorter than an ELF64 header through e_flags");
  }
  if (image[0] != 0x7F || image[1] != 'E' || image[2] != 'L' || image[3] != 'F') {
    return support::Status::error(support::diagnostic_id::kFileUnreadable,
                                  "the module image does not begin with the ELF magic, so it is "
                                  "not a cubin and carries no EF_CUDA_SM");
  }
  if (image[kIdentClass] != kClass64 || image[kIdentData] != kDataLittleEndian) {
    return support::Status::error(
        support::diagnostic_id::kFileUnreadable,
        "the module image is ELF class " + std::to_string(image[kIdentClass]) + " data encoding " +
            std::to_string(image[kIdentData]) +
            "; this project's cubins are 64-bit little-endian and no other form is read here");
  }
  static_assert(kIdentBytes == 16, "e_type follows a sixteen-byte e_ident");
  const std::uint16_t machine = load_u16(image + kOffsetMachine);
  if (machine != kElfMachineCuda) {
    return support::Status::error(support::diagnostic_id::kFileUnreadable,
                                  "the module image has e_machine " + std::to_string(machine) +
                                      ", not EM_CUDA (" + std::to_string(kElfMachineCuda) +
                                      "), so it is an ELF but not a cubin");
  }

  // CUDA ELF ABI 7 stores EF_CUDA_SM in bits 7:0 (CUDA 12.8 sm_89:
  // 0x590559). ABI 8 moved it to bits 15:8 (CUDA 13.3 sm_89: 0x6005904,
  // sm_120: 0x6007802). The ABI byte selects the layout; guessing from the
  // device would decode forward-compatible modules with the wrong table.
  const std::uint32_t flags = load_u32(image + kOffsetFlags);
  const std::uint32_t sm_version =
      image[kIdentAbiVersion] >= kCudaElfAbiV8 ? (flags >> 8) & 0xFFu
                                               : flags & 0xFFu;
  if (sm_version_out != nullptr) {
    *sm_version_out = sm_version;
  }
  return support::Status::ok();
}

support::Status read_cubin_target_file(const std::string& path, std::uint32_t* sm_version_out) {
  std::FILE* file = std::fopen(path.c_str(), "rb");
  if (file == nullptr) {
    return support::Status::error(support::diagnostic_id::kFileUnreadable,
                                  "cannot open the dumped cubin " + path);
  }
  std::vector<std::uint8_t> header(kHeaderBytes, 0);
  const std::size_t read = std::fread(header.data(), 1, header.size(), file);
  std::fclose(file);
  if (read != header.size()) {
    return support::Status::error(support::diagnostic_id::kFileUnreadable,
                                  "the dumped cubin " + path + " ended after " +
                                      std::to_string(read) + " bytes, before e_flags");
  }
  return read_cubin_target(header.data(), header.size(), sm_version_out);
}

support::Status container_target_id(std::uint32_t sm_version, std::uint32_t* target_id_out) {
  const trace::TraceTargetDescriptor* target =
      trace::trace_target_by_sm_version(sm_version);
  if (target != nullptr && trace::has_control_decoder(target->target_id)) {
    if (target_id_out != nullptr) {
      *target_id_out = target->target_id;
    }
    return support::Status::ok();
  }
  return support::Status::error(
      support::diagnostic_id::kDecoderUnavailable,
      "the module is sm_" + std::to_string(sm_version) +
          " and this build has no registered control decoder for it; spec-02 s.10 stops here, at "
          "instrumentation time, rather than writing a container that decodes wrongly");
}

}  // namespace tracer
}  // namespace nvarchsim
