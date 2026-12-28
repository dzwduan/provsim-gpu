// The one table of compiled rows.
//
// A row reaches the harness by being here and by having a manifest beside its
// source; main.cu refuses to run if the two disagree in either direction. This
// file is the half a compiler checks: an entry naming a row whose accessor does
// not link fails the build rather than the run.
//
// Two rows of the acceptance set are deferred and are deliberately not entries
// here:
//
//     L1 and L2 capacity   the working-set size at which each level stops
//                          holding the set, read as the size at which the
//                          measured latency steps up to the next level's
//     DRAM bandwidth       the rate the memory system sustains once neither
//                          level holds the working set
//
// Neither is a region between two clock reads on one resident CTA. Both are a
// sweep over a working set larger than one SM's own structures, which is a
// different instrument from the one this harness is, and putting them here as
// empty entries would make the table say they exist. They are named here, in the
// record preamble main.cu writes, and in the manifest set's own documentation,
// so that a deferred row cannot become a missing row without one of those
// changing.

#include "row.h"

const BenchPointCode* control_bits_points(unsigned* count);
const BenchPointCode* subcore_memory_points(unsigned* count);
const BenchPointCode* mma_interval_points(unsigned* count);
const BenchPointCode* alu_latency_points(unsigned* count);
const BenchPointCode* alu_throughput_points(unsigned* count);
const BenchPointCode* barrier_dependence_points(unsigned* count);
const BenchPointCode* shared_bank_conflict_points(unsigned* count);
const BenchPointCode* coalescing_points(unsigned* count);
const BenchPointCode* divergence_points(unsigned* count);
const BenchPointCode* constant_l0_points(unsigned* count);
const BenchPointCode* constant_set_points(unsigned* count);
const BenchPointCode* ldsm_points(unsigned* count);
const BenchPointCode* ldgsts_points(unsigned* count);
const BenchPointCode* async_group_points(unsigned* count);
const BenchPointCode* rf_bank_conflict_points(unsigned* count);
const BenchPointCode* rf_cache_points(unsigned* count);
const BenchPointCode* warp_scheduling_points(unsigned* count);
const BenchPointCode* co_issue_points(unsigned* count);
const BenchPointCode* interval_source_points(unsigned* count);
const BenchPointCode* spinloop_points(unsigned* count);
const BenchPointCode* instruction_supply_points(unsigned* count);

const BenchRowCode* microbench_row_table(unsigned* count) {
  static BenchRowCode table[21];
  static bool built = false;
  if (!built) {
    table[0].entry = "control_bits";
    table[0].points = control_bits_points(&table[0].point_count);
    table[1].entry = "subcore_memory";
    table[1].points = subcore_memory_points(&table[1].point_count);
    table[2].entry = "mma_interval";
    table[2].points = mma_interval_points(&table[2].point_count);
    table[3].entry = "alu_latency";
    table[3].points = alu_latency_points(&table[3].point_count);
    table[4].entry = "alu_throughput";
    table[4].points = alu_throughput_points(&table[4].point_count);
    table[5].entry = "barrier_dependence";
    table[5].points = barrier_dependence_points(&table[5].point_count);
    table[6].entry = "shared_bank_conflict";
    table[6].points = shared_bank_conflict_points(&table[6].point_count);
    table[7].entry = "coalescing";
    table[7].points = coalescing_points(&table[7].point_count);
    table[8].entry = "divergence";
    table[8].points = divergence_points(&table[8].point_count);
    table[9].entry = "constant_l0";
    table[9].points = constant_l0_points(&table[9].point_count);
    table[10].entry = "constant_set";
    table[10].points = constant_set_points(&table[10].point_count);
    table[11].entry = "ldsm";
    table[11].points = ldsm_points(&table[11].point_count);
    table[12].entry = "ldgsts";
    table[12].points = ldgsts_points(&table[12].point_count);
    table[13].entry = "async_group";
    table[13].points = async_group_points(&table[13].point_count);
    table[14].entry = "rf_bank_conflict";
    table[14].points = rf_bank_conflict_points(&table[14].point_count);
    table[15].entry = "rf_cache";
    table[15].points = rf_cache_points(&table[15].point_count);
    table[16].entry = "warp_scheduling";
    table[16].points = warp_scheduling_points(&table[16].point_count);
    table[17].entry = "co_issue";
    table[17].points = co_issue_points(&table[17].point_count);
    table[18].entry = "interval_source";
    table[18].points = interval_source_points(&table[18].point_count);
    table[19].entry = "spinloop";
    table[19].points = spinloop_points(&table[19].point_count);
    table[20].entry = "instruction_supply";
    table[20].points = instruction_supply_points(&table[20].point_count);
    built = true;
  }
  *count = sizeof(table) / sizeof(table[0]);
  return table;
}
