// Subject: a name selects an implementation, and a name nothing registered is a
// named failure rather than a default.
//
// The template is exercised twice: once for the ComponentFactory the seam
// declares, which is this layer's own instantiation, and once for a factory
// interface declared here whose product is not a Component. The second is what
// says the registry is over the factory interface rather than over
// ComponentFactory, which is the property L3 needs when it instantiates it for
// model::SmEnvironmentFactory. This file names no type outside engine/, which is
// what lets the layer-boundary check pass at all. spec-03 section 6.

#include <memory>
#include <string>
#include <type_traits>
#include <vector>

#include "check.h"
#include "engine/engine_seam.h"
#include "engine/registry.h"
#include "support/config_tree.h"
#include "support/diagnostic.h"
#include "support/status.h"

using nvarchsim::engine::Component;
using nvarchsim::engine::ComponentFactory;
using nvarchsim::engine::Cycle;
using nvarchsim::engine::Engine;
using nvarchsim::engine::EventTag;
using nvarchsim::engine::FactoryProduct;
using nvarchsim::engine::Registry;
using nvarchsim::support::ConfigTree;
using nvarchsim::support::Status;
using nvarchsim::test::Failures;
namespace diagnostic_id = nvarchsim::support::diagnostic_id;

namespace {

// The trait stands in for spec-03 section 6's typename Factory::Product, which
// the frozen ComponentFactory does not declare. If it ever computes something
// other than what the factory returns, this stops compiling rather than
// producing a registry whose out parameter is the wrong type.
static_assert(std::is_same<FactoryProduct<ComponentFactory>::Type,
                           std::unique_ptr<Component> >::value,
              "the component factory's product is a unique_ptr<Component>");

class NamedComponent : public Component {
 public:
  explicit NamedComponent(const char* name) : name_(name) {}

  const char* name() const override { return name_; }

  void on_event(Engine& engine, Cycle now, const EventTag& tag) override {
    static_cast<void>(engine);
    static_cast<void>(now);
    static_cast<void>(tag);
  }

 private:
  const char* name_;
};

class NamedComponentFactory : public ComponentFactory {
 public:
  explicit NamedComponentFactory(const char* name) : name_(name), calls_(0) {}

  std::unique_ptr<Component> create(const ConfigTree& config) override {
    static_cast<void>(config);
    ++calls_;
    return std::unique_ptr<Component>(new NamedComponent(name_));
  }

  int calls() const { return calls_; }

 private:
  const char* name_;
  int calls_;
};

// A product that is not a Component, and its own factory interface. L3's
// SmEnvironment is this shape: the thing being selected is not what this layer's
// factory builds, and the registry has to work for it without this layer knowing
// the type.
class Widget {
 public:
  explicit Widget(int kind) : kind_(kind) {}
  int kind() const { return kind_; }

 private:
  int kind_;
};

class WidgetFactory {
 public:
  virtual ~WidgetFactory() {}
  virtual std::unique_ptr<Widget> create(const ConfigTree& config) = 0;
};

class KindWidgetFactory : public WidgetFactory {
 public:
  explicit KindWidgetFactory(int kind) : kind_(kind) {}

  std::unique_ptr<Widget> create(const ConfigTree& config) override {
    static_cast<void>(config);
    return std::unique_ptr<Widget>(new Widget(kind_));
  }

 private:
  int kind_;
};

bool contains(const std::string& text, const std::string& needle) {
  return text.find(needle) != std::string::npos;
}

void check_component_registry(Failures& failures) {
  const ConfigTree config;
  NamedComponentFactory fixed_latency("fixed-latency");
  NamedComponentFactory null_memory("null");

  Registry<ComponentFactory> registry;
  NVARCHSIM_CHECK(failures, registry.register_factory("fixed_latency", &fixed_latency).is_ok());
  NVARCHSIM_CHECK(failures, registry.register_factory("null", &null_memory).is_ok());

  // Lexicographic and not registration order, so two runs are compared as two
  // lists rather than as two orders.
  const std::vector<std::string> names = registry.registered_names();
  NVARCHSIM_CHECK(failures, names.size() == 2);
  if (names.size() == 2) {
    NVARCHSIM_CHECK(failures, names[0] == "fixed_latency");
    NVARCHSIM_CHECK(failures, names[1] == "null");
  }

  std::unique_ptr<Component> built;
  NVARCHSIM_CHECK(failures, registry.create("null", config, &built).is_ok());
  NVARCHSIM_CHECK(failures, built.get() != nullptr);
  if (built.get() != nullptr) {
    NVARCHSIM_CHECK(failures, std::string(built->name()) == "null");
  }
  NVARCHSIM_CHECK(failures, null_memory.calls() == 1);
  NVARCHSIM_CHECK(failures, fixed_latency.calls() == 0);

  // A second registration of one name is a failure and not a replacement, and
  // the factory that was there first is the one that stays.
  NamedComponentFactory impostor("impostor");
  const Status duplicate = registry.register_factory("null", &impostor);
  NVARCHSIM_CHECK(failures, !duplicate.is_ok());
  if (!duplicate.is_ok()) {
    NVARCHSIM_CHECK(failures, std::string(duplicate.identifier()) ==
                                  std::string(diagnostic_id::kFactoryNameDuplicate));
    NVARCHSIM_CHECK_MSG(failures, contains(duplicate.detail(), "null"), duplicate.detail());
  }
  NVARCHSIM_CHECK(failures, registry.registered_names().size() == 2);
  NVARCHSIM_CHECK(failures, registry.create("null", config, &built).is_ok());
  NVARCHSIM_CHECK(failures, impostor.calls() == 0);
  NVARCHSIM_CHECK(failures, null_memory.calls() == 2);
}

void check_unregistered_name_is_named(Failures& failures) {
  const ConfigTree config;
  NamedComponentFactory two_level("two-level");
  Registry<ComponentFactory> registry;
  NVARCHSIM_CHECK(failures, registry.register_factory("two_level", &two_level).is_ok());

  // The out parameter is set to something no factory here can produce, so a
  // create that wrote before deciding is visible rather than inferred.
  std::unique_ptr<Component> built(new NamedComponent("untouched"));
  const Status unknown = registry.create("two-level", config, &built);
  NVARCHSIM_CHECK(failures, !unknown.is_ok());
  if (!unknown.is_ok()) {
    NVARCHSIM_CHECK(failures, std::string(unknown.identifier()) ==
                                  std::string(diagnostic_id::kFactoryNameUnknown));
    // The names that are registered are in the detail: a rejection that did not
    // list them would make a typo look like a defect, and a silent fallback to a
    // default would make it look like a result.
    NVARCHSIM_CHECK_MSG(failures, contains(unknown.detail(), "two_level"), unknown.detail());
    NVARCHSIM_CHECK_MSG(failures, contains(unknown.detail(), "two-level"), unknown.detail());
  }
  NVARCHSIM_CHECK(failures, built.get() != nullptr &&
                                std::string(built->name()) == "untouched");
  NVARCHSIM_CHECK(failures, two_level.calls() == 0);

  // An empty registry names none rather than saying nothing.
  Registry<ComponentFactory> empty;
  const Status none = empty.create("anything", config, &built);
  NVARCHSIM_CHECK(failures, !none.is_ok());
  NVARCHSIM_CHECK_MSG(failures, contains(none.detail(), "none"), none.detail());
}

void check_registry_is_over_the_interface(Failures& failures) {
  const ConfigTree config;
  KindWidgetFactory first(11);
  KindWidgetFactory second(22);

  Registry<WidgetFactory> registry;
  NVARCHSIM_CHECK(failures, registry.register_factory("second", &second).is_ok());
  NVARCHSIM_CHECK(failures, registry.register_factory("first", &first).is_ok());

  std::unique_ptr<Widget> widget;
  NVARCHSIM_CHECK(failures, registry.create("first", config, &widget).is_ok());
  NVARCHSIM_CHECK(failures, widget.get() != nullptr && widget->kind() == 11);
  NVARCHSIM_CHECK(failures, registry.create("second", config, &widget).is_ok());
  NVARCHSIM_CHECK(failures, widget.get() != nullptr && widget->kind() == 22);

  const std::vector<std::string> names = registry.registered_names();
  NVARCHSIM_CHECK(failures, names.size() == 2 && names[0] == "first" && names[1] == "second");

  const Status unknown = registry.create("third", config, &widget);
  NVARCHSIM_CHECK(failures, !unknown.is_ok());
  if (!unknown.is_ok()) {
    NVARCHSIM_CHECK(failures, std::string(unknown.identifier()) ==
                                  std::string(diagnostic_id::kFactoryNameUnknown));
  }
  // The product of the failed create is the one the previous create built, not
  // a null the caller would have to distinguish from a built one.
  NVARCHSIM_CHECK(failures, widget.get() != nullptr && widget->kind() == 22);

  // Two registries in one process are independent, for the same reason two
  // Engines are: neither type has static storage.
  Registry<WidgetFactory> other;
  NVARCHSIM_CHECK(failures, other.registered_names().empty());
  NVARCHSIM_CHECK(failures, other.register_factory("first", &first).is_ok());
  NVARCHSIM_CHECK(failures, registry.registered_names().size() == 2);
}

}  // namespace

int main() {
  Failures failures;
  check_component_registry(failures);
  check_unregistered_name_is_named(failures);
  check_registry_is_over_the_interface(failures);
  return failures.report("engine registry");
}
