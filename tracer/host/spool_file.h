#ifndef NVARCHSIM_TRACER_SPOOL_FILE_H
#define NVARCHSIM_TRACER_SPOOL_FILE_H

#include <cstdio>
#include <string>
#include <vector>

#include "support/status.h"
#include "tracer/host/spool_record.h"

// The spool, spec-02 section 6.
//
// DR-0011 requires the allocation table to be complete and canonically ordered
// before the dynamic section opens, and the allocation set of a program is not
// complete until the program is. A producer therefore prepasses or spools, and
// spec-02 section 6 rules out the prepass: running the program twice doubles
// the run time of the one stage that carries the instrumentation cost, and it
// is only correct for programs whose allocation set does not depend on their
// own output.
//
// So the capture stage writes here and the encode stage reads back. The file
// has no header and no index. It is a concatenation of the records of
// spool_record.h in the order the channel delivered them, which is what lets
// the receiver thread write the bytes it drained without parsing them: the
// receiver is the one part of this tool that runs while the GPU does, and
// spec-02 section 5 is about not making it do work.
//
// Order across warps is arrival order and is not reproducible; order within a
// warp is program order and is. spec-02 section 9 is why that is enough: a warp
// pushes its own records in program order through one channel, so the encode
// stage recovers each warp's subsequence by selecting on identity, and nothing
// downstream reads the interleaving.

namespace nvarchsim {
namespace tracer {

class SpoolWriter {
 public:
  SpoolWriter();
  ~SpoolWriter();

  SpoolWriter(const SpoolWriter&) = delete;
  SpoolWriter& operator=(const SpoolWriter&) = delete;

  support::Status open(const std::string& path);

  // Appends bytes exactly as given. The caller is the channel receiver and the
  // bytes are whole records, because NVBit's channel delivers whole pushes.
  support::Status append(const void* bytes, std::size_t length);

  support::Status close();

  std::uint64_t bytes_written() const { return bytes_written_; }
  const std::string& path() const { return path_; }

 private:
  std::FILE* file_;
  std::uint64_t bytes_written_;
  std::string path_;
};

class SpoolReader {
 public:
  SpoolReader();
  ~SpoolReader();

  SpoolReader(const SpoolReader&) = delete;
  SpoolReader& operator=(const SpoolReader&) = delete;

  support::Status open(const std::string& path);

  // Fills *have with false at end of file. addrs points into storage this
  // object owns and is valid until the next call; it is null when the record
  // carries no addresses. A record that runs past the end of the file is
  // NVSUP-E-FILE-UNREADABLE naming the offset, because a truncated spool
  // produces a container that is short by an unknown amount rather than one
  // that is wrong in a visible way.
  support::Status next(bool* have, SpoolRecord* record, const std::uint64_t** addrs);

  support::Status close();

 private:
  support::Status fill(std::size_t needed, bool* enough);

  std::FILE* file_;
  std::string path_;
  std::vector<std::uint8_t> buffer_;
  std::size_t position_;
  std::size_t filled_;
  std::uint64_t consumed_;
  bool at_end_;
  std::vector<std::uint64_t> addresses_;
};

}  // namespace tracer
}  // namespace nvarchsim

#endif  // NVARCHSIM_TRACER_SPOOL_FILE_H
