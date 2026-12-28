#include "tracer/host/spool_file.h"

#include <cstring>

#include "support/diagnostic.h"

namespace nvarchsim {
namespace tracer {

namespace {

// One read of the spool per this many bytes. The figure is not derived from
// anything and does not need to be: it trades a syscall count against a
// resident buffer in a stage that runs after the traced process has stopped
// and competes with nothing.
constexpr std::size_t kReadBufferBytes = 1u << 20;

}  // namespace

SpoolWriter::SpoolWriter() : file_(nullptr), bytes_written_(0) {}

SpoolWriter::~SpoolWriter() {
  if (file_ != nullptr) {
    std::fclose(file_);
    file_ = nullptr;
  }
}

support::Status SpoolWriter::open(const std::string& path) {
  file_ = std::fopen(path.c_str(), "wb");
  if (file_ == nullptr) {
    return support::Status::error(support::diagnostic_id::kFileUnwritable,
                                  "cannot open the spool " + path + " for writing");
  }
  path_ = path;
  bytes_written_ = 0;
  return support::Status::ok();
}

support::Status SpoolWriter::append(const void* bytes, std::size_t length) {
  if (file_ == nullptr) {
    return support::Status::error(support::diagnostic_id::kFileUnwritable,
                                  "the spool is not open");
  }
  if (length == 0) {
    return support::Status::ok();
  }
  const std::size_t written = std::fwrite(bytes, 1, length, file_);
  if (written != length) {
    return support::Status::error(support::diagnostic_id::kFileUnwritable,
                                  "the spool " + path_ + " took " + std::to_string(written) +
                                      " of " + std::to_string(length) + " bytes");
  }
  bytes_written_ += written;
  return support::Status::ok();
}

support::Status SpoolWriter::close() {
  if (file_ == nullptr) {
    return support::Status::ok();
  }
  const int result = std::fclose(file_);
  file_ = nullptr;
  if (result != 0) {
    return support::Status::error(support::diagnostic_id::kFileUnwritable,
                                  "the spool " + path_ + " failed to close cleanly");
  }
  return support::Status::ok();
}

SpoolReader::SpoolReader()
    : file_(nullptr), position_(0), filled_(0), consumed_(0), at_end_(false) {}

SpoolReader::~SpoolReader() {
  if (file_ != nullptr) {
    std::fclose(file_);
    file_ = nullptr;
  }
}

support::Status SpoolReader::open(const std::string& path) {
  file_ = std::fopen(path.c_str(), "rb");
  if (file_ == nullptr) {
    return support::Status::error(support::diagnostic_id::kFileUnreadable,
                                  "cannot open the spool " + path + " for reading");
  }
  path_ = path;
  buffer_.assign(kReadBufferBytes, 0);
  position_ = 0;
  filled_ = 0;
  consumed_ = 0;
  at_end_ = false;
  addresses_.reserve(kLanesPerWarp);
  return support::Status::ok();
}

support::Status SpoolReader::fill(std::size_t needed, bool* enough) {
  *enough = (filled_ - position_) >= needed;
  if (*enough || at_end_) {
    return support::Status::ok();
  }
  // Move the partial record to the front rather than growing the buffer. The
  // buffer is a megabyte and the longest record is 276 bytes, so the move is
  // bounded by the record and happens once per buffer.
  const std::size_t remainder = filled_ - position_;
  if (remainder > 0 && position_ > 0) {
    std::memmove(buffer_.data(), buffer_.data() + position_, remainder);
  }
  position_ = 0;
  filled_ = remainder;
  const std::size_t room = buffer_.size() - filled_;
  const std::size_t read = std::fread(buffer_.data() + filled_, 1, room, file_);
  filled_ += read;
  if (read < room) {
    at_end_ = true;
    if (std::ferror(file_) != 0) {
      return support::Status::error(support::diagnostic_id::kFileUnreadable,
                                    "the spool " + path_ + " failed while reading at byte " +
                                        std::to_string(consumed_));
    }
  }
  *enough = (filled_ - position_) >= needed;
  return support::Status::ok();
}

support::Status SpoolReader::next(bool* have, SpoolRecord* record, const std::uint64_t** addrs) {
  *have = false;
  if (addrs != nullptr) {
    *addrs = nullptr;
  }
  if (file_ == nullptr) {
    return support::Status::error(support::diagnostic_id::kFileUnreadable,
                                  "the spool is not open");
  }

  bool enough = false;
  support::Status status = fill(sizeof(SpoolRecord), &enough);
  if (!status.is_ok()) {
    return status;
  }
  if (!enough) {
    if (filled_ == position_) {
      return support::Status::ok();  // a clean end of file
    }
    return support::Status::error(
        support::diagnostic_id::kFileUnreadable,
        "the spool " + path_ + " ends with " + std::to_string(filled_ - position_) +
            " bytes at offset " + std::to_string(consumed_) + ", short of a record");
  }

  SpoolRecord head;
  std::memcpy(&head, buffer_.data() + position_, sizeof(SpoolRecord));
  const std::size_t payload = static_cast<std::size_t>(head.addr_count) * sizeof(std::uint64_t);
  const std::size_t total = sizeof(SpoolRecord) + payload;

  status = fill(total, &enough);
  if (!status.is_ok()) {
    return status;
  }
  if (!enough) {
    return support::Status::error(support::diagnostic_id::kFileUnreadable,
                                  "the spool " + path_ + " holds a record at offset " +
                                      std::to_string(consumed_) + " declaring " +
                                      std::to_string(head.addr_count) +
                                      " addresses that run past the end of the file");
  }

  // The record is re-read after fill(), because fill() may have moved it.
  std::memcpy(&head, buffer_.data() + position_, sizeof(SpoolRecord));
  addresses_.assign(head.addr_count, 0);
  if (payload > 0) {
    // memcpy rather than a cast: the address array begins twenty bytes into a
    // record whose own offset is a multiple of four, so it is four-byte
    // aligned and a uint64_t pointer to it would not be validly formed.
    std::memcpy(addresses_.data(), buffer_.data() + position_ + sizeof(SpoolRecord), payload);
  }

  position_ += total;
  consumed_ += total;
  *record = head;
  if (addrs != nullptr && head.addr_count > 0) {
    *addrs = addresses_.data();
  }
  *have = true;
  return support::Status::ok();
}

support::Status SpoolReader::close() {
  if (file_ == nullptr) {
    return support::Status::ok();
  }
  std::fclose(file_);
  file_ = nullptr;
  return support::Status::ok();
}

}  // namespace tracer
}  // namespace nvarchsim
