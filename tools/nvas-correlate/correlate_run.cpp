#include "correlate_run.h"

#include <dirent.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <map>
#include <ostream>
#include <set>
#include <sstream>

#include "support/config_tree.h"
#include "support/diagnostic.h"
#include "support/parameter_provenance.h"
#include "support/status.h"
#include "validate/measurement_record.h"

namespace nvarchsim {
namespace tools {

namespace {

// One point of one row, with the hardware number, the model number, and the
// evidence each residual class is allowed to draw on. Every share below is
// computed by the cascade in decompose() and none of them is read from a file.
struct Point {
  Point()
      : hw_cycles(0.0),
        operations(0),
        passes(0),
        dispersion(0.0),
        region_instructions(0),
        expected_tag(support::ProvenanceTag::kAssumed),
        replayed(false),
        sim_cycles(0.0),
        sim_finished(false),
        rows_inside(0),
        warps_with_region(0),
        has_cross(false),
        cross_cycles(0.0),
        has_a1(false),
        a1_cycles(0.0),
        error(0.0),
        rel_error(0.0),
        clock_share(0.0),
        address_share(0.0),
        provenance_share(0.0),
        fidelity_share(0.0),
        unattributed_share(0.0) {}

  std::string row;        // the row's human name, as the record heads it
  std::string symbol;     // the kernel symbol, unique across the set
  std::string mechanism;  // the one mechanism this point isolates
  std::string spec;       // the section that owns the mechanism
  std::string unit;       // what the measured value counts

  double hw_cycles;  // the clock64() difference around the region
  unsigned long long operations;
  unsigned long long passes;
  double dispersion;  // max minus min over surviving repetitions, per operation
  std::size_t region_instructions;
  support::ProvenanceTag expected_tag;

  bool replayed;
  std::string reason;  // why not, when it was not
  double sim_cycles;
  bool sim_finished;
  std::uint64_t rows_inside;
  std::uint64_t warps_with_region;

  bool has_cross;
  double cross_cycles;  // the same kernel's interval on the other part
  bool has_a1;
  double a1_cycles;  // the same replay under the second declared A1 hash

  double error;      // sim minus hardware
  double rel_error;  // error over hardware

  double clock_share;
  double address_share;
  double provenance_share;
  double fidelity_share;
  double unattributed_share;
};

std::string number(double value, int digits) {
  std::ostringstream out;
  out << std::fixed << std::setprecision(digits) << value;
  return out.str();
}

std::string pad(const std::string& text, std::size_t width) {
  if (text.size() >= width) {
    return text;
  }
  return text + std::string(width - text.size(), ' ');
}

std::string lead(const std::string& text, std::size_t width) {
  if (text.size() >= width) {
    return text;
  }
  return std::string(width - text.size(), ' ') + text;
}

// The three trailing components of "<entry>.<symbol>.sim.txt". The record does
// not carry the manifest's row entry -- it heads a row by its human name -- so
// a report is found by the symbol, which is unique across the acceptance set.
bool symbol_of_report(const std::string& name, std::string* out) {
  const std::string suffix = ".sim.txt";
  if (name.size() <= suffix.size() || name.compare(name.size() - suffix.size(), suffix.size(),
                                                   suffix) != 0) {
    return false;
  }
  const std::string stem = name.substr(0, name.size() - suffix.size());
  const std::string::size_type dot = stem.find('.');
  if (dot == std::string::npos || dot + 1 >= stem.size()) {
    return false;
  }
  *out = stem.substr(dot + 1);
  return true;
}

support::Status index_reports(const std::string& directory,
                              std::map<std::string, std::string>* by_symbol) {
  DIR* handle = opendir(directory.c_str());
  if (handle == nullptr) {
    return support::Status::error(support::diagnostic_id::kFileUnreadable,
                                  "no directory at " + directory +
                                      ", which is where the campaign writes one report per point");
  }
  for (struct dirent* entry = readdir(handle); entry != nullptr; entry = readdir(handle)) {
    std::string symbol;
    const std::string name(entry->d_name);
    if (symbol_of_report(name, &symbol)) {
      (*by_symbol)[symbol] = directory + "/" + name;
    }
  }
  closedir(handle);
  return support::Status::ok();
}

// campaign.txt: "<entry> <symbol> <outcome> [reason]", one line per point, plus
// a final summary line. Only the points that did not replay are read from it;
// a point that replayed is read from its report.
void index_campaign(const std::string& directory, std::map<std::string, std::string>* reason) {
  std::ifstream file((directory + "/campaign.txt").c_str());
  if (!file) {
    return;
  }
  std::string line;
  while (std::getline(file, line)) {
    std::istringstream fields(line);
    std::string entry;
    std::string symbol;
    std::string outcome;
    if (!(fields >> entry >> symbol >> outcome)) {
      continue;
    }
    // The writer emits a closed set of outcomes and then one summary line,
    // "points N, traced N, replayed N", carrying no marker that separates it
    // from a point. Reading only the outcomes it emits skips that line by
    // construction: its third field is "traced", and parsed as a point it
    // enters the map under the symbol "69," and sorts ahead of every real one,
    // so the reason quoted below would be a fragment of the summary instead of
    // a diagnostic. "ok" is skipped by the same test, because a point that
    // replayed is read from its report and not from here.
    if (outcome != "replay-failed" && outcome != "trace-failed" && outcome != "no-container") {
      continue;
    }
    std::string rest;
    std::getline(fields, rest);
    while (!rest.empty() && rest[0] == ' ') {
      rest.erase(0, 1);
    }
    (*reason)[symbol] = outcome + (rest.empty() ? std::string() : ": " + rest);
  }
}

// A report that records a fault is not a replay: the run reached the end of the
// container with a diagnostic, and its cycle count is the cost of however much
// of the region the model got through before it refused. Both faults disqualify
// it, and both are read here rather than at each caller, because the two
// callers below read the same reports -- the second hash is the same campaign
// replayed under another A1 -- so a rejection either one does not make is a
// rejection the other one's cycles get past.
bool replay_faulted(const support::ConfigTree& tree, std::string* reason) {
  static const char* const kFaults[] = {"sim.fault", "sim.region.fault"};
  for (std::size_t i = 0; i < sizeof(kFaults) / sizeof(kFaults[0]); ++i) {
    const std::string prefix(kFaults[i]);
    std::string fault;
    if (tree.get_str(prefix + ".identifier", &fault).is_ok() && fault != "none") {
      std::string detail;
      tree.get_str(prefix + ".detail", &detail);
      *reason = fault + ": " + detail;
      return true;
    }
  }
  return false;
}

// The cycle count of one replay, and what the region filter saw.
bool read_replay(const std::string& path, Point* point, std::string* reason) {
  support::ConfigTree tree;
  std::vector<std::string> paths;
  paths.push_back(path);
  const support::Status loaded = support::load_config(paths, &tree);
  if (!loaded.is_ok()) {
    *reason = "report-unreadable: " + loaded.detail();
    return false;
  }

  if (replay_faulted(tree, reason)) {
    return false;
  }

  std::uint64_t cycles = 0;
  if (!tree.get_u64("sim.cycles", &cycles).is_ok()) {
    *reason = "report-incomplete: no sim.cycles";
    return false;
  }
  point->sim_cycles = static_cast<double>(cycles);

  std::uint64_t finished = 0;
  tree.get_u64("sim.finished", &finished);
  point->sim_finished = finished != 0;
  tree.get_u64("sim.region.rows_inside", &point->rows_inside);
  tree.get_u64("sim.region.warps_with_region", &point->warps_with_region);
  return true;
}

bool read_replay_cycles(const std::string& path, double* cycles) {
  support::ConfigTree tree;
  std::vector<std::string> paths;
  paths.push_back(path);
  if (!support::load_config(paths, &tree).is_ok()) {
    return false;
  }
  std::string reason;
  if (replay_faulted(tree, &reason)) {
    return false;
  }
  std::uint64_t value = 0;
  if (!tree.get_u64("sim.cycles", &value).is_ok()) {
    return false;
  }
  *cycles = static_cast<double>(value);
  return true;
}

double take(double* remaining, double bound) {
  const double available = bound > 0.0 ? bound : 0.0;
  const double amount = available < *remaining ? available : *remaining;
  *remaining -= amount;
  return amount;
}

// spec-07 section 5's classes, in the order each one's evidence bears on the
// point. The order is a judgement and it is stated here because it decides
// which class absorbs an amount two classes could both reach:
//
//   1  clock behaviour        the instrument's own spread, on this point
//   2  address mapping        this model's own output, on this point, moved by
//                             a declared change of the A1 hash
//   3  latency provenance     this kernel's hardware reading on the other part,
//                             which is what an ampere-measured tag means
//   4  trace fidelity         rows the region executed and the container did
//                             not deliver, at the issue floor of one per cycle
//                             per warp
//   5  declared-unmodelled    no derivable magnitude; see the report
//   6  unattributed           what is left
//
// One and two are measured on the point itself, three is measured on the point
// but on other silicon, four is a count converted by a floor argument. Nothing
// below converts a count into cycles by any other route, and nothing below
// gives a class an amount larger than its own evidence.
void decompose(Point* point) {
  point->error = point->sim_cycles - point->hw_cycles;
  point->rel_error = point->hw_cycles > 0.0 ? point->error / point->hw_cycles : 0.0;
  double remaining = std::fabs(point->error);

  // The record states the dispersion per operation, because that is the unit
  // the row is read in; the residual is in interval cycles, so it is the
  // dispersion times what the interval was divided by.
  point->clock_share =
      take(&remaining, point->dispersion * static_cast<double>(point->operations));

  point->address_share =
      point->has_a1 ? take(&remaining, std::fabs(point->a1_cycles - point->sim_cycles)) : 0.0;

  const bool weaker_than_target = support::provenance_tag_stronger(
      support::ProvenanceTag::kAdaMeasured, point->expected_tag);
  point->provenance_share =
      (weaker_than_target && point->has_cross)
          ? take(&remaining, std::fabs(point->hw_cycles - point->cross_cycles))
          : 0.0;

  const double expected_rows = static_cast<double>(point->region_instructions) *
                               static_cast<double>(point->passes) *
                               static_cast<double>(point->warps_with_region);
  const double missing = expected_rows - static_cast<double>(point->rows_inside);
  const double warps = point->warps_with_region > 0 ? static_cast<double>(point->warps_with_region)
                                                    : 1.0;
  point->fidelity_share = missing > 0.0 ? take(&remaining, missing / warps) : 0.0;

  point->unattributed_share = remaining;
}

double pearson(const std::vector<double>& x, const std::vector<double>& y) {
  if (x.size() < 2 || x.size() != y.size()) {
    return 0.0;
  }
  double sum_x = 0.0;
  double sum_y = 0.0;
  for (std::size_t i = 0; i < x.size(); ++i) {
    sum_x += x[i];
    sum_y += y[i];
  }
  const double mean_x = sum_x / static_cast<double>(x.size());
  const double mean_y = sum_y / static_cast<double>(y.size());
  double covariance = 0.0;
  double variance_x = 0.0;
  double variance_y = 0.0;
  for (std::size_t i = 0; i < x.size(); ++i) {
    const double dx = x[i] - mean_x;
    const double dy = y[i] - mean_y;
    covariance += dx * dy;
    variance_x += dx * dx;
    variance_y += dy * dy;
  }
  if (variance_x <= 0.0 || variance_y <= 0.0) {
    return 0.0;
  }
  return covariance / std::sqrt(variance_x * variance_y);
}

double quantile(const std::vector<double>& sorted, double fraction) {
  if (sorted.empty()) {
    return 0.0;
  }
  const double position = fraction * static_cast<double>(sorted.size() - 1);
  const std::size_t low = static_cast<std::size_t>(position);
  const std::size_t high = low + 1 < sorted.size() ? low + 1 : low;
  const double weight = position - static_cast<double>(low);
  return sorted[low] * (1.0 - weight) + sorted[high] * weight;
}

// The tag census over the composed configuration. Every parameter carries its
// tag at <key>.provenance, so this counts what the model as a whole rests on
// without naming a single parameter here.
std::map<std::string, std::size_t> tag_census(const support::ConfigTree& config) {
  std::map<std::string, std::size_t> census;
  const std::vector<std::string> keys = config.keys_under("");
  for (std::size_t i = 0; i < keys.size(); ++i) {
    const std::string& key = keys[i];
    const std::string suffix = std::string(".") + support::provenance_key_suffix();
    if (key.size() <= suffix.size() ||
        key.compare(key.size() - suffix.size(), suffix.size(), suffix) != 0) {
      continue;
    }
    std::string text;
    if (config.get_str(key, &text).is_ok()) {
      census[text] += 1;
    }
  }
  return census;
}

}  // namespace

CorrelateOptions::CorrelateOptions()
    : record_path(), cross_record_path(), sim_dir(), sim_a1_dir(), config_paths() {}

int correlate(const CorrelateOptions& options, std::ostream& report, std::ostream& errors) {
  validate::MeasurementEnvironment environment;
  std::vector<validate::MeasurementPoint> measured;
  const support::Status read =
      validate::read_measurement_record(options.record_path, &environment, &measured);
  if (!read.is_ok()) {
    errors << "nvas-correlate: " << read.identifier() << ": " << read.detail() << "\n";
    return kCorrelateExitNotRunnable;
  }

  std::map<std::string, double> cross_by_symbol;
  validate::MeasurementEnvironment cross_environment;
  if (!options.cross_record_path.empty()) {
    std::vector<validate::MeasurementPoint> cross;
    const support::Status other =
        validate::read_measurement_record(options.cross_record_path, &cross_environment, &cross);
    if (!other.is_ok()) {
      errors << "nvas-correlate: " << other.identifier() << ": " << other.detail() << "\n";
      return kCorrelateExitNotRunnable;
    }
    for (std::size_t i = 0; i < cross.size(); ++i) {
      cross_by_symbol[cross[i].symbol] = cross[i].region_cycles;
    }
  }

  std::map<std::string, std::string> reports;
  const support::Status indexed = index_reports(options.sim_dir, &reports);
  if (!indexed.is_ok()) {
    errors << "nvas-correlate: " << indexed.identifier() << ": " << indexed.detail() << "\n";
    return kCorrelateExitNotRunnable;
  }
  std::map<std::string, std::string> campaign_reason;
  index_campaign(options.sim_dir, &campaign_reason);

  // The same treatment the primary directory gets. A path that cannot be read
  // yields no report, and the address-mapping section below cannot tell that
  // from a campaign that ran and produced none: it would print "not measured"
  // over a mistyped path and the reader would take a bad argument for a
  // measurement outcome. An explicit --sim-a1 is a statement that the second
  // hash was run, so it has to be readable.
  std::map<std::string, std::string> a1_reports;
  std::map<std::string, std::string> a1_reason;
  if (!options.sim_a1_dir.empty()) {
    const support::Status a1_indexed = index_reports(options.sim_a1_dir, &a1_reports);
    if (!a1_indexed.is_ok()) {
      errors << "nvas-correlate: " << a1_indexed.identifier() << ": " << a1_indexed.detail()
             << "\n";
      return kCorrelateExitNotRunnable;
    }
    index_campaign(options.sim_a1_dir, &a1_reason);
  }

  support::ConfigTree config;
  if (!options.config_paths.empty()) {
    const support::Status loaded = support::load_config(options.config_paths, &config);
    if (!loaded.is_ok()) {
      errors << "nvas-correlate: " << loaded.identifier() << ": " << loaded.detail() << "\n";
      return kCorrelateExitNotRunnable;
    }
  }

  std::vector<Point> points;
  points.reserve(measured.size());
  for (std::size_t i = 0; i < measured.size(); ++i) {
    const validate::MeasurementPoint& source = measured[i];
    Point point;
    point.row = source.row;
    point.symbol = source.symbol;
    point.mechanism = source.mechanism;
    point.spec = source.spec;
    point.unit = source.measured.key();
    point.hw_cycles = source.region_cycles;
    point.operations = source.operations;
    point.passes = source.passes;
    point.dispersion = source.dispersion;
    point.region_instructions = source.region_instructions;
    point.expected_tag = source.expected.tag();

    const std::map<std::string, double>::const_iterator other =
        cross_by_symbol.find(point.symbol);
    if (other != cross_by_symbol.end()) {
      point.has_cross = true;
      point.cross_cycles = other->second;
    }

    const std::map<std::string, std::string>::const_iterator found = reports.find(point.symbol);
    if (found == reports.end()) {
      const std::map<std::string, std::string>::const_iterator why =
          campaign_reason.find(point.symbol);
      point.reason = why != campaign_reason.end() ? why->second
                                                  : std::string("no report in ") + options.sim_dir;
    } else {
      point.replayed = read_replay(found->second, &point, &point.reason);
    }

    if (point.replayed) {
      const std::map<std::string, std::string>::const_iterator second =
          a1_reports.find(point.symbol);
      if (second != a1_reports.end()) {
        point.has_a1 = read_replay_cycles(second->second, &point.a1_cycles);
      }
      decompose(&point);
    }
    points.push_back(point);
  }

  std::size_t replayed = 0;
  for (std::size_t i = 0; i < points.size(); ++i) {
    if (points[i].replayed) {
      replayed += 1;
    }
  }

  report << "# Stage 4 correlation: one region, two clocks\n\n";
  report << "Produced by tools/nvas-correlate. Every hardware figure is the difference of two\n";
  report << "in-kernel clock64() reads around a region, from " << options.record_path
         << ". Every\n";
  report << "model figure is the engine cycle count of a replay of the same region of the same\n";
  report << "container, sliced to the same two program counters, from " << options.sim_dir
         << ".\n";
  report << "Neither is a kernel wall time and neither is divided before it is compared.\n\n";

  report << "```\n";
  report << "target host         " << environment.host << "\n";
  report << "gpu                 " << environment.gpu_name << "\n";
  report << "compute capability  " << environment.compute_capability << "\n";
  report << "clock behaviour     " << environment.clock_behaviour << "\n";
  report << "recorded at         " << environment.recorded_at << "\n";
  if (!options.cross_record_path.empty()) {
    report << "other part          " << cross_environment.host << " (" << cross_environment.gpu_name
           << "), read for the latency-provenance class only\n";
  }
  report << "points in the set   " << points.size() << "\n";
  report << "points replayed     " << replayed << "\n";
  report << "```\n\n";

  // ---------------------------------------------------------------------
  report << "## Per-mechanism results\n\n";
  report << "One block per row of the acceptance set. The mechanism line is the row's own\n";
  report << "statement of the single mechanism it isolates; a point that does not isolate one\n";
  report << "does not belong in the set. `tag` is the provenance of the parameter the row's\n";
  report << "expected value rests on. target-measured and the historical ada-measured tag both\n";
  report << "state that the number was measured on this part; weaker tags do not.\n";

  std::string current_row;
  for (std::size_t i = 0; i < points.size(); ++i) {
    const Point& point = points[i];
    if (point.row != current_row) {
      current_row = point.row;
      report << "\n### " << point.row << "\n\n";
      report << "mechanism: " << point.mechanism << "\n";
      report << "owning spec: " << point.spec << "\n\n";
      report << "```\n";
      report << pad("point", 26) << lead("hw cycles", 14) << lead("model cycles", 14)
             << lead("rel err", 11) << "  tag\n";
    }
    report << pad(point.symbol, 26) << lead(number(point.hw_cycles, 1), 14);
    if (point.replayed) {
      report << lead(number(point.sim_cycles, 1), 14)
             << lead(number(100.0 * point.rel_error, 2) + "%", 11);
    } else {
      report << lead("not replayed", 14) << lead("--", 11);
    }
    report << "  " << support::provenance_tag_name(point.expected_tag) << "\n";
    if (i + 1 == points.size() || points[i + 1].row != current_row) {
      report << "```\n";
    }
  }

  // ---------------------------------------------------------------------
  report << "\n## Points the pipeline could not carry\n\n";
  report << "A point that cannot be traced or cannot be replayed is a result of the exit\n";
  report << "measurement and not an absence from it. Each is here with the reason the run\n";
  report << "gave, and none of them is replaced by a substitute kernel.\n\n";
  report << "```\n";
  std::size_t not_replayed = 0;
  for (std::size_t i = 0; i < points.size(); ++i) {
    if (points[i].replayed) {
      continue;
    }
    not_replayed += 1;
    report << pad(points[i].symbol, 26) << points[i].reason << "\n";
  }
  if (not_replayed == 0) {
    report << "every point of the set replayed\n";
  }
  report << "```\n";

  // ---------------------------------------------------------------------
  std::vector<double> relative;
  std::vector<double> absolute_relative;
  std::vector<double> hardware;
  std::vector<double> model;
  for (std::size_t i = 0; i < points.size(); ++i) {
    if (!points[i].replayed) {
      continue;
    }
    relative.push_back(points[i].rel_error);
    absolute_relative.push_back(std::fabs(points[i].rel_error));
    hardware.push_back(points[i].hw_cycles);
    model.push_back(points[i].sim_cycles);
  }
  std::vector<double> sorted_relative = relative;
  std::sort(sorted_relative.begin(), sorted_relative.end());

  report << "\n## The distribution of per-kernel relative error\n\n";
  report << "The per-kernel figures above are the result. This is their distribution, which is\n";
  report << "the second thing about them, and the two aggregate figures below are the third and\n";
  report << "the fourth. None of the four is a gate: DR-0003 makes the gate structural.\n\n";
  report << "```\n";
  if (sorted_relative.empty()) {
    report << "no point replayed, so there is no distribution\n";
  } else {
    report << "points           " << sorted_relative.size() << "\n";
    report << "minimum          " << number(100.0 * sorted_relative.front(), 2) << "%\n";
    report << "lower quartile   " << number(100.0 * quantile(sorted_relative, 0.25), 2) << "%\n";
    report << "median           " << number(100.0 * quantile(sorted_relative, 0.50), 2) << "%\n";
    report << "upper quartile   " << number(100.0 * quantile(sorted_relative, 0.75), 2) << "%\n";
    report << "maximum          " << number(100.0 * sorted_relative.back(), 2) << "%\n";
    report << "\n";
    const double edges[] = {0.01, 0.05, 0.10, 0.25, 0.50, 1.00};
    const char* const labels[] = {"within  1%", "within  5%", "within 10%",
                                  "within 25%", "within 50%", "within 100%"};
    for (std::size_t band = 0; band < 6; ++band) {
      std::size_t count = 0;
      for (std::size_t i = 0; i < absolute_relative.size(); ++i) {
        if (absolute_relative[i] <= edges[band]) {
          count += 1;
        }
      }
      report << labels[band] << "       " << count << " of " << absolute_relative.size() << "\n";
    }
    std::size_t beyond = 0;
    for (std::size_t i = 0; i < absolute_relative.size(); ++i) {
      if (absolute_relative[i] > 1.0) {
        beyond += 1;
      }
    }
    report << "beyond 100%      " << beyond << " of " << absolute_relative.size() << "\n";
  }
  report << "```\n";

  report << "\n## Correlation coefficient\n\n";
  report << "Pearson r over the replayed points, model interval against hardware interval, in\n";
  report << "cycles and undivided.\n\n";
  report << "```\n";
  report << "r                " << number(pearson(hardware, model), 4) << " over "
         << hardware.size() << " points\n";
  report << "```\n";

  double mape = 0.0;
  for (std::size_t i = 0; i < absolute_relative.size(); ++i) {
    mape += absolute_relative[i];
  }
  if (!absolute_relative.empty()) {
    mape = 100.0 * mape / static_cast<double>(absolute_relative.size());
  }
  report << "\n## Mean absolute percentage error\n\n";
  report << "Last, and never on its own. It is one number over a set whose points differ by\n";
  report << "four orders of magnitude in interval length, so it weighs a 4-cycle row and a\n";
  report << "40000-cycle row equally and says nothing about which mechanism moved.\n\n";
  report << "```\n";
  report << "MAPE             " << number(mape, 2) << "% over " << absolute_relative.size()
         << " points\n";
  report << "```\n";

  // ---------------------------------------------------------------------
  double total = 0.0;
  double clock_total = 0.0;
  double address_total = 0.0;
  double provenance_total = 0.0;
  double fidelity_total = 0.0;
  double unattributed_total = 0.0;
  for (std::size_t i = 0; i < points.size(); ++i) {
    if (!points[i].replayed) {
      continue;
    }
    total += std::fabs(points[i].error);
    clock_total += points[i].clock_share;
    address_total += points[i].address_share;
    provenance_total += points[i].provenance_share;
    fidelity_total += points[i].fidelity_share;
    unattributed_total += points[i].unattributed_share;
  }
  const double named = clock_total + address_total + provenance_total + fidelity_total;
  const double reconstructed = named + unattributed_total;
  const double drift = reconstructed - total;

  report << "\n## Residual decomposition\n\n";
  report << "The residual is the sum over replayed points of the absolute difference between\n";
  report << "the model's interval and the hardware's, in cycles. The classes are spec-07\n";
  report << "section 5's closed list and nothing may be added to it. Each class takes only what\n";
  report << "its own evidence supports, capped by what is left of the point's own error; the\n";
  report << "order in which they take is stated in tools/nvas-correlate/correlate_run.cpp and it\n";
  report << "is the order in which the evidence bears on the point. `unattributed` is the only\n";
  report << "class that is a remainder, and its size is the measure of what is not understood.\n\n";
  report << "```\n";
  report << pad("class", 42) << lead("cycles", 16) << lead("share", 10) << "\n";
  const double denominator = total > 0.0 ? total : 1.0;
  report << pad("latency provenance", 42) << lead(number(provenance_total, 1), 16)
         << lead(number(100.0 * provenance_total / denominator, 2) + "%", 10) << "\n";
  report << pad("declared-unmodelled: spec-04 section 12", 42) << lead("0.0", 16)
         << lead("0.00%", 10) << "\n";
  report << pad("declared-unmodelled: spec-05 section 12", 42) << lead("0.0", 16)
         << lead("0.00%", 10) << "\n";
  report << pad("declared-unmodelled: spec-06 section 10", 42) << lead("0.0", 16)
         << lead("0.00%", 10) << "\n";
  report << pad("address-mapping assumptions", 42) << lead(number(address_total, 1), 16)
         << lead(number(100.0 * address_total / denominator, 2) + "%", 10) << "\n";
  report << pad("trace fidelity", 42) << lead(number(fidelity_total, 1), 16)
         << lead(number(100.0 * fidelity_total / denominator, 2) + "%", 10) << "\n";
  report << pad("clock behaviour", 42) << lead(number(clock_total, 1), 16)
         << lead(number(100.0 * clock_total / denominator, 2) + "%", 10) << "\n";
  report << pad("unattributed", 42) << lead(number(unattributed_total, 1), 16)
         << lead(number(100.0 * unattributed_total / denominator, 2) + "%", 10) << "\n";
  report << pad("", 42) << lead("----------------", 16) << "\n";
  report << pad("sum of the classes", 42) << lead(number(reconstructed, 1), 16) << "\n";
  report << pad("residual, summed independently", 42) << lead(number(total, 1), 16) << "\n";
  report << pad("reconstruction drift", 42) << lead(number(drift, 1), 16) << "\n";
  report << "```\n\n";
  report << "The three declared-unmodelled rows are zero and are not empty. No row of the\n";
  report << "acceptance set isolates a declared-unmodelled mechanism -- a row that did would\n";
  report << "fail AC-3, which requires each row to isolate one mechanism the model has -- so\n";
  report << "there is no point whose error is a measurement of one of those lists. Where such a\n";
  report << "mechanism is reached by a row, its magnitude is not separable from the rest of that\n";
  report << "row's error, and an amount that cannot be separated stays in `unattributed` rather\n";
  report << "than being placed in a named class.\n";

  // ---------------------------------------------------------------------
  report << "\n## Address-mapping sensitivity\n\n";
  report << "spec-07 section 5 attaches a procedure to this class: run the correlation twice\n";
  report << "under two declared A1 hashes and report the delta. If the delta is comparable to\n";
  report << "the residual, the hash is a first-order parameter and the model owes a measurement.\n\n";
  report << "```\n";
  if (options.sim_a1_dir.empty()) {
    report << "second hash not run; the procedure was not executed\n";
  } else {
    std::size_t compared = 0;
    double moved = 0.0;
    for (std::size_t i = 0; i < points.size(); ++i) {
      if (points[i].replayed && points[i].has_a1) {
        compared += 1;
        moved += std::fabs(points[i].a1_cycles - points[i].sim_cycles);
      }
    }
    report << "points under both hashes   " << compared << " of " << replayed << " replayed\n";
    report << "summed movement            " << number(moved, 1) << " cycles\n";
    report << "residual                   " << number(total, 1) << " cycles\n";
    if (compared == 0) {
      // Zero points under both hashes is the shape a broken run would also
      // have, so the reason the second hash gave is quoted rather than left to
      // be inferred. Quoting one point's reason is only honest while they
      // agree, so the number of distinct ones is counted and stated.
      std::string why = "the second hash produced no report";
      std::set<std::string> distinct;
      for (std::map<std::string, std::string>::const_iterator it = a1_reason.begin();
           it != a1_reason.end(); ++it) {
        distinct.insert(it->second);
      }
      if (!distinct.empty()) {
        why = *distinct.begin();
      }
      report << "outcome                    not measured: " << why << "\n";
      if (distinct.size() > 1) {
        report << "                           and " << (distinct.size() - 1)
               << " other reason(s); campaign.txt holds them all\n";
      }
    }
  }
  report << "```\n";

  // ---------------------------------------------------------------------
  report << "\n## What the model rests on\n\n";
  report << "The provenance census over the composed configuration. Every parameter carries its\n";
  report << "tag beside it, so this counts the whole model rather than a list somebody kept.\n\n";
  report << "```\n";
  const std::map<std::string, std::size_t> census = tag_census(config);
  if (census.empty()) {
    report << "no configuration was composed for this report\n";
  }
  for (std::map<std::string, std::size_t>::const_iterator it = census.begin(); it != census.end();
       ++it) {
    report << pad(it->first, 20) << lead(std::to_string(it->second), 6) << " parameters\n";
  }
  report << "```\n";

  if (std::fabs(drift) > 1e-6) {
    errors << "nvas-correlate: the decomposition sums to " << number(reconstructed, 6)
           << " cycles and the residual is " << number(total, 6)
           << "; a decomposition that does not reconstruct the total is not one\n";
    return kCorrelateExitFailed;
  }
  return kCorrelateExitOk;
}

}  // namespace tools
}  // namespace nvarchsim
