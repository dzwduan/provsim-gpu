#include "model/runtime_dependency_graph.h"

#include <algorithm>
#include <string>

#include "support/diagnostic.h"

namespace nvarchsim {
namespace model {

RuntimeDependencyGraph::RuntimeDependencyGraph()
    : nodes_(), events_(), finalized_(false) {}

void RuntimeDependencyGraph::clear() {
  nodes_.clear();
  events_.clear();
  finalized_ = false;
}

RuntimeDependencyGraph::Node* RuntimeDependencyGraph::find_node(
    std::uint32_t sequence) {
  for (Node& node : nodes_) {
    if (node.sequence == sequence) return &node;
  }
  return nullptr;
}

const RuntimeDependencyGraph::Node* RuntimeDependencyGraph::find_node(
    std::uint32_t sequence) const {
  for (const Node& node : nodes_) {
    if (node.sequence == sequence) return &node;
  }
  return nullptr;
}

const RuntimeDependencyGraph::Event* RuntimeDependencyGraph::find_event(
    std::uint64_t event_id) const {
  for (const Event& event : events_) {
    if (event.id == event_id) return &event;
  }
  return nullptr;
}

support::Status RuntimeDependencyGraph::add_node(std::uint32_t sequence,
                                                 std::uint64_t stream) {
  if (finalized_) {
    return support::Status::error(
        support::diagnostic_id::kIntegrity,
        "runtime dependency graph was modified after finalize");
  }
  if (find_node(sequence) != nullptr) {
    return support::Status::error(
        support::diagnostic_id::kIntegrity,
        "runtime dependency graph repeats node " + std::to_string(sequence));
  }
  Node node{sequence, stream, {}};
  for (std::vector<Node>::const_reverse_iterator previous = nodes_.rbegin();
       previous != nodes_.rend(); ++previous) {
    if (previous->stream == stream) {
      node.predecessors.push_back(previous->sequence);
      break;
    }
  }
  nodes_.push_back(node);
  return support::Status::ok();
}

support::Status RuntimeDependencyGraph::record_event(
    std::uint64_t event_id, std::uint32_t producer_sequence) {
  if (finalized_) {
    return support::Status::error(
        support::diagnostic_id::kIntegrity,
        "runtime dependency graph was modified after finalize");
  }
  if (find_node(producer_sequence) == nullptr) {
    return support::Status::error(
        support::diagnostic_id::kIntegrity,
        "event record names an unknown runtime node");
  }
  if (find_event(event_id) != nullptr) {
    return support::Status::error(
        support::diagnostic_id::kIntegrity,
        "runtime dependency graph repeats event " + std::to_string(event_id));
  }
  events_.push_back(Event{event_id, producer_sequence});
  return support::Status::ok();
}

support::Status RuntimeDependencyGraph::wait_event(
    std::uint32_t consumer_sequence, std::uint64_t event_id) {
  if (finalized_) {
    return support::Status::error(
        support::diagnostic_id::kIntegrity,
        "runtime dependency graph was modified after finalize");
  }
  Node* consumer = find_node(consumer_sequence);
  const Event* event = find_event(event_id);
  if (consumer == nullptr || event == nullptr) {
    return support::Status::error(
        support::diagnostic_id::kFidelityUnavailable,
        "stream wait lacks a matching event record");
  }
  if (std::find(consumer->predecessors.begin(), consumer->predecessors.end(),
                event->producer_sequence) == consumer->predecessors.end()) {
    consumer->predecessors.push_back(event->producer_sequence);
  }
  return support::Status::ok();
}

support::Status RuntimeDependencyGraph::finalize() {
  for (const Node& node : nodes_) {
    for (std::uint32_t predecessor : node.predecessors) {
      if (find_node(predecessor) == nullptr || predecessor == node.sequence) {
        return support::Status::error(
            support::diagnostic_id::kIntegrity,
            "runtime dependency graph contains an invalid predecessor");
      }
    }
  }
  // A cyclic wait graph has no executable node and must be rejected before a
  // scheduler can turn it into an unbounded run.
  std::vector<std::uint8_t> state(nodes_.size(), 0);
  const auto index_of = [this](std::uint32_t sequence) -> std::size_t {
    for (std::size_t i = 0; i < nodes_.size(); ++i) {
      if (nodes_[i].sequence == sequence) return i;
    }
    return nodes_.size();
  };
  const auto visit = [&](const auto& self, std::size_t index) -> bool {
    if (state[index] == 1) return false;
    if (state[index] == 2) return true;
    state[index] = 1;
    for (std::uint32_t predecessor : nodes_[index].predecessors) {
      const std::size_t predecessor_index = index_of(predecessor);
      if (predecessor_index == nodes_.size() ||
          !self(self, predecessor_index)) return false;
    }
    state[index] = 2;
    return true;
  };
  for (std::size_t i = 0; i < nodes_.size(); ++i) {
    if (!visit(visit, i)) {
      return support::Status::error(
          support::diagnostic_id::kIntegrity,
          "runtime dependency graph contains a cycle");
    }
  }
  finalized_ = true;
  return support::Status::ok();
}

std::size_t RuntimeDependencyGraph::stream_count() const {
  std::vector<std::uint64_t> streams;
  for (const Node& node : nodes_) {
    if (std::find(streams.begin(), streams.end(), node.stream) == streams.end()) {
      streams.push_back(node.stream);
    }
  }
  return streams.size();
}

bool RuntimeDependencyGraph::has_cross_stream_edges() const {
  return cross_stream_edge_count() != 0;
}

std::size_t RuntimeDependencyGraph::cross_stream_edge_count() const {
  std::size_t count = 0;
  for (const Node& node : nodes_) {
    for (std::uint32_t predecessor_sequence : node.predecessors) {
      const Node* predecessor = find_node(predecessor_sequence);
      if (predecessor != nullptr && predecessor->stream != node.stream) ++count;
    }
  }
  return count;
}

std::size_t RuntimeDependencyGraph::dependency_record_count() const {
  return events_.size();
}

bool RuntimeDependencyGraph::requires_dependency_records() const {
  return stream_count() > 1 && !has_cross_stream_edges();
}

bool RuntimeDependencyGraph::ready(
    std::uint32_t sequence,
    const std::vector<std::uint32_t>& completed) const {
  const Node* node = find_node(sequence);
  if (node == nullptr) return false;
  for (std::uint32_t predecessor : node->predecessors) {
    if (std::find(completed.begin(), completed.end(), predecessor) == completed.end()) {
      return false;
    }
  }
  return true;
}

}  // namespace model
}  // namespace nvarchsim
