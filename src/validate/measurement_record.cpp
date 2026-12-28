#include "validate/measurement_record.h"

#include <fstream>
#include <iomanip>
#include <sstream>

#include "support/diagnostic.h"

namespace nvarchsim {
namespace validate {
namespace {

void write_environment(std::ostream& out, const MeasurementEnvironment& environment) {
  out << "```\n";
  out << "host                " << environment.host << "\n";
  out << "gpu                 " << environment.gpu_name << "\n";
  out << "compute capability  " << environment.compute_capability << "\n";
  out << "driver              " << environment.driver_version << "\n";
  out << "cuda toolkit        " << environment.toolkit_version << "\n";
  out << "nvcc command line   " << environment.nvcc_command_line << "\n";
  out << "sass architecture   " << environment.architecture << "\n";
  out << "clock behaviour     " << environment.clock_behaviour << "\n";
  out << "recorded at         " << environment.recorded_at << "\n";
  out << "```\n";
}

// A record line is "<name><padding><value>", and the name is the run of
// characters before the first two-or-more space gap. Splitting on that gap
// rather than on a fixed column means the two sides stay in step through a name
// long enough to change the padding, and it leaves a wrapped value -- the clock
// behaviour is a driver's own multi-line refusal -- as a line with no gap,
// which the caller appends to the field it is continuing.
bool split_field(const std::string& line, std::string* name, std::string* value) {
  const std::size_t gap = line.find("  ");
  if (gap == std::string::npos || gap == 0) {
    return false;
  }
  std::size_t start = gap;
  while (start < line.size() && line[start] == ' ') {
    ++start;
  }
  if (start == line.size()) {
    return false;
  }
  *name = line.substr(0, gap);
  *value = line.substr(start);
  return true;
}

support::Status malformed(const std::string& path, const std::string& what) {
  return support::Status::error(support::diagnostic_id::kFileUnreadable,
                                path + " is not a measurement record this reader understands: " +
                                    what);
}

// "<key> = <value>[, bound <b>] [<tag>]", which is QuotedValue::text(). The key
// is a unit written in prose and the value is a number, so the separator is
// found from the right: a unit containing " = " would otherwise take the split
// with it.
support::Status parse_quoted(const std::string& path, const std::string& field,
                             const std::string& text, support::QuotedValue* out) {
  const std::size_t open = text.rfind('[');
  const std::size_t close = text.rfind(']');
  if (open == std::string::npos || close != text.size() - 1 || close < open) {
    return malformed(path, "the " + field + " line ends without a provenance tag: " + text);
  }
  const std::string tag_text = text.substr(open + 1, close - open - 1);
  support::ProvenanceTag tag = support::ProvenanceTag::kAssumed;
  const support::Status parsed = support::parse_provenance_tag(tag_text, &tag);
  if (!parsed.is_ok()) {
    return parsed;
  }

  std::string head = text.substr(0, open);
  while (!head.empty() && head[head.size() - 1] == ' ') {
    head.erase(head.size() - 1);
  }
  std::string bound;
  const std::size_t bound_at = head.rfind(", bound ");
  if (bound_at != std::string::npos) {
    bound = head.substr(bound_at + 8);
    head = head.substr(0, bound_at);
  }
  const std::size_t equals = head.rfind(" = ");
  if (equals == std::string::npos) {
    return malformed(path, "the " + field + " line has no \" = \" between unit and value: " + text);
  }
  return support::QuotedValue::make(head.substr(0, equals), head.substr(equals + 3), tag, bound,
                                    out);
}

}  // namespace

support::Status write_measurement_record(const std::string& path, const std::string& title,
                                         const std::string& preamble,
                                         const MeasurementEnvironment& environment,
                                         const std::vector<MeasurementPoint>& points) {
  std::ofstream file(path.c_str());
  if (!file.is_open()) {
    return support::Status::error(support::diagnostic_id::kFileUnwritable,
                                  "cannot write the measurement record to " + path);
  }

  file << "# " << title << "\n\n";
  file << preamble << "\n\n";
  file << "## Environment\n\n";
  write_environment(file, environment);

  file << "\n## Measurements\n\n";
  file << "Every value below is the difference of two in-kernel clock64() reads, divided by the\n";
  file << "number of operations the kernel counted between them. The dispersion is the maximum\n";
  file << "minus the minimum over the repetitions that survived the clock tolerance; repetitions\n";
  file << "the clock moved through are discarded rather than averaged, and their count is here.\n\n";

  for (std::size_t i = 0; i < points.size(); ++i) {
    const MeasurementPoint& point = points[i];
    file << "### " << point.row << " -- " << point.label << "\n\n";
    file << "```\n";
    file << "kernel              " << point.symbol << "\n";
    file << "mechanism           " << point.mechanism << "\n";
    file << "owning spec         " << point.spec << "\n";
    file << "measured            " << point.measured.text() << "\n";
    file << "expected            " << point.expected.text() << "\n";
    file << "repetitions         " << point.repetitions << " kept, " << point.discarded
         << " discarded on clock movement\n";
    file << std::fixed << std::setprecision(4);
    file << "dispersion          " << point.dispersion << "\n";
    file << "interval            " << point.region_cycles << " cycles over " << point.operations
         << " operations and " << point.passes << " passes\n";
    file.unsetf(std::ios_base::floatfield);
    file << "co-residency        peak " << point.observed_peak_ctas << " CTA per SM, declared "
         << point.residency_claim << "\n";
    file << "region              " << point.region_instructions
         << " instructions between the two clock reads\n";
    file << "```\n\n";
    file << "Region SASS as read from the binary this run executed:\n\n";
    file << "```\n" << point.region_sass << "```\n\n";
  }

  file.flush();
  if (!file.good()) {
    return support::Status::error(support::diagnostic_id::kFileUnwritable,
                                  "the measurement record at " + path + " was not fully written");
  }
  return support::Status::ok();
}

support::Status read_measurement_record(const std::string& path,
                                        MeasurementEnvironment* environment,
                                        std::vector<MeasurementPoint>* points) {
  std::ifstream file(path.c_str());
  if (!file.is_open()) {
    return support::Status::error(support::diagnostic_id::kFileUnreadable,
                                  "cannot read the measurement record at " + path);
  }
  points->clear();

  //     ## Environment       ```  fields  ```
  //     ### row -- label     ```  fields  ```  prose  ```  SASS  ```
  //
  // Two fenced blocks per point and only the first carries fields, so the
  // fences are counted from the heading rather than searched for.
  bool in_environment = false;
  int fences_since_heading = -1;
  std::string* continuation = nullptr;
  std::string line;
  while (std::getline(file, line)) {
    if (!line.empty() && line[line.size() - 1] == '\r') {
      line.erase(line.size() - 1);
    }
    if (line == "## Environment") {
      in_environment = true;
      fences_since_heading = 0;
      continuation = nullptr;
      continue;
    }
    if (line.compare(0, 4, "### ") == 0) {
      const std::string heading = line.substr(4);
      const std::size_t split = heading.find(" -- ");
      if (split == std::string::npos) {
        return malformed(path, "the heading \"" + heading + "\" is not \"<row> -- <label>\"");
      }
      MeasurementPoint point;
      point.row = heading.substr(0, split);
      point.label = heading.substr(split + 4);
      point.repetitions = 0;
      point.discarded = 0;
      point.dispersion = 0.0;
      point.region_cycles = 0.0;
      point.operations = 0;
      point.passes = 0;
      point.observed_peak_ctas = 0;
      point.region_instructions = 0;
      points->push_back(point);
      in_environment = false;
      fences_since_heading = 0;
      continuation = nullptr;
      continue;
    }
    if (line == "```") {
      if (fences_since_heading >= 0) {
        fences_since_heading += 1;
      }
      continuation = nullptr;
      continue;
    }
    // Fields live inside the first fenced block after a heading, which is
    // fences_since_heading == 1: one fence opened it and the next closes it.
    if (fences_since_heading != 1) {
      continue;
    }

    std::string name;
    std::string value;
    if (!split_field(line, &name, &value)) {
      if (continuation != nullptr) {
        *continuation += "\n" + line;
      }
      continue;
    }
    continuation = nullptr;

    if (in_environment) {
      if (name == "host") {
        environment->host = value;
        continuation = &environment->host;
      } else if (name == "gpu") {
        environment->gpu_name = value;
      } else if (name == "compute capability") {
        environment->compute_capability = value;
      } else if (name == "driver") {
        environment->driver_version = value;
      } else if (name == "cuda toolkit") {
        environment->toolkit_version = value;
      } else if (name == "nvcc command line") {
        environment->nvcc_command_line = value;
      } else if (name == "sass architecture") {
        environment->architecture = value;
      } else if (name == "clock behaviour") {
        environment->clock_behaviour = value;
        continuation = &environment->clock_behaviour;
      } else if (name == "recorded at") {
        environment->recorded_at = value;
      }
      continue;
    }
    if (points->empty()) {
      return malformed(path, "a field line appears before any \"### \" heading: " + line);
    }
    MeasurementPoint& point = points->back();

    if (name == "kernel") {
      point.symbol = value;
    } else if (name == "mechanism") {
      point.mechanism = value;
      continuation = &point.mechanism;
    } else if (name == "owning spec") {
      point.spec = value;
    } else if (name == "measured" || name == "expected") {
      support::QuotedValue quoted;
      const support::Status parsed = parse_quoted(path, name, value, &quoted);
      if (!parsed.is_ok()) {
        return parsed;
      }
      if (name == "measured") {
        point.measured = quoted;
      } else {
        point.expected = quoted;
      }
    } else if (name == "repetitions") {
      std::istringstream fields(value);
      std::string word;
      if (!(fields >> point.repetitions >> word >> point.discarded)) {
        return malformed(path, "the repetitions line of " + point.symbol + " is " + value);
      }
    } else if (name == "dispersion") {
      std::istringstream(value) >> point.dispersion;
    } else if (name == "interval") {
      std::istringstream fields(value);
      std::string word;
      if (!(fields >> point.region_cycles >> word >> word >> point.operations >> word >> word >>
            point.passes)) {
        return malformed(path, "the interval line of " + point.symbol + " is " + value);
      }
    } else if (name == "co-residency") {
      std::istringstream fields(value);
      std::string word;
      if (!(fields >> word >> point.observed_peak_ctas)) {
        return malformed(path, "the co-residency line of " + point.symbol + " is " + value);
      }
      const std::size_t declared = value.find("declared ");
      if (declared != std::string::npos) {
        point.residency_claim = value.substr(declared + 9);
      }
    } else if (name == "region") {
      std::istringstream(value) >> point.region_instructions;
    }
  }

  if (points->empty()) {
    return malformed(path, "it holds no \"### <row> -- <label>\" heading");
  }
  for (std::size_t i = 0; i < points->size(); ++i) {
    const MeasurementPoint& point = (*points)[i];
    if (point.symbol.empty()) {
      return malformed(path, "the point \"" + point.row + " -- " + point.label +
                                 "\" states no kernel");
    }
    if (point.operations == 0) {
      return malformed(path, "the point " + point.symbol +
                                 " states no interval line, so it was written before the record "
                                 "carried the undivided region cycles and cannot be correlated "
                                 "against a replay; re-run the harness on the host it names");
    }
  }
  return support::Status::ok();
}

}  // namespace validate
}  // namespace nvarchsim
