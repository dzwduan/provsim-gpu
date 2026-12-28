#include <cstdint>
#include <string>
#include <vector>

#include "check.h"
#include "model/runtime_dependency_graph.h"
#include "support/diagnostic.h"

int main() {
  nvarchsim::test::Failures failures;
  nvarchsim::model::RuntimeDependencyGraph graph;
  nvarchsim::support::Status status = graph.add_node(1, 10);
  NVARCHSIM_CHECK(failures, status.is_ok());
  status = graph.add_node(2, 10);
  NVARCHSIM_CHECK(failures, status.is_ok());
  status = graph.finalize();
  NVARCHSIM_CHECK(failures, status.is_ok());
  NVARCHSIM_CHECK(failures, graph.stream_count() == 1);
  NVARCHSIM_CHECK(failures, !graph.requires_dependency_records());
  NVARCHSIM_CHECK(failures, !graph.ready(2, std::vector<std::uint32_t>()));
  NVARCHSIM_CHECK(failures, graph.ready(2, std::vector<std::uint32_t>(1, 1)));

  nvarchsim::model::RuntimeDependencyGraph cross;
  NVARCHSIM_CHECK(failures, cross.add_node(3, 20).is_ok());
  NVARCHSIM_CHECK(failures, cross.add_node(4, 30).is_ok());
  NVARCHSIM_CHECK(failures, cross.requires_dependency_records());
  status = cross.wait_event(4, 99);
  NVARCHSIM_CHECK(failures, !status.is_ok());
  NVARCHSIM_CHECK(failures,
                  std::string(status.identifier()) ==
                      nvarchsim::support::diagnostic_id::kFidelityUnavailable);
  NVARCHSIM_CHECK(failures, cross.record_event(99, 3).is_ok());
  NVARCHSIM_CHECK(failures, cross.dependency_record_count() == 1);
  NVARCHSIM_CHECK(failures, cross.wait_event(4, 99).is_ok());
  NVARCHSIM_CHECK(failures, cross.has_cross_stream_edges());
  NVARCHSIM_CHECK(failures, cross.finalize().is_ok());
  NVARCHSIM_CHECK(failures, cross.ready(4, std::vector<std::uint32_t>(1, 3)));
  return failures.report("model-runtime-dependency-graph");
}
