#ifndef NVARCHSIM_MODEL_RUNTIME_DEPENDENCY_GRAPH_H
#define NVARCHSIM_MODEL_RUNTIME_DEPENDENCY_GRAPH_H

#include <cstddef>
#include <cstdint>
#include <vector>

#include "support/status.h"

namespace nvarchsim {
namespace model {

// Runtime ordering is kept separate from CTA admission. A node is one CUDA
// launch or copy completion, identified by the trace's sequence number; event
// records and waits add edges without changing the placement policy.
class RuntimeDependencyGraph {
 public:
  RuntimeDependencyGraph();

  void clear();
  support::Status add_node(std::uint32_t sequence, std::uint64_t stream);
  support::Status record_event(std::uint64_t event_id,
                               std::uint32_t producer_sequence);
  support::Status wait_event(std::uint32_t consumer_sequence,
                             std::uint64_t event_id);
  support::Status finalize();

  std::size_t node_count() const { return nodes_.size(); }
  std::size_t stream_count() const;
  std::size_t cross_stream_edge_count() const;
  std::size_t dependency_record_count() const;
  bool has_cross_stream_edges() const;
  bool requires_dependency_records() const;
  bool ready(std::uint32_t sequence,
             const std::vector<std::uint32_t>& completed) const;

 private:
  struct Node {
    std::uint32_t sequence;
    std::uint64_t stream;
    std::vector<std::uint32_t> predecessors;
  };

  struct Event {
    std::uint64_t id;
    std::uint32_t producer_sequence;
  };

  Node* find_node(std::uint32_t sequence);
  const Node* find_node(std::uint32_t sequence) const;
  const Event* find_event(std::uint64_t event_id) const;

  std::vector<Node> nodes_;
  std::vector<Event> events_;
  bool finalized_;
};

}  // namespace model
}  // namespace nvarchsim

#endif  // NVARCHSIM_MODEL_RUNTIME_DEPENDENCY_GRAPH_H
