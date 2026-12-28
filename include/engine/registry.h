#ifndef NVARCHSIM_ENGINE_REGISTRY_H
#define NVARCHSIM_ENGINE_REGISTRY_H

#include <algorithm>
#include <string>
#include <utility>
#include <vector>

#include "support/config_tree.h"
#include "support/diagnostic.h"
#include "support/status.h"

namespace nvarchsim {
namespace engine {

// The type a factory produces.
//
// spec-03 section 6 writes the registry's out parameter as
// typename Factory::Product*. The ComponentFactory the seam declares has no
// such member typedef and the seam is fixed at Stage 0, so the product type is
// read off the factory's own create instead of being asked of the factory as a
// second declaration. The shape is the one the spec states -- an out parameter
// pointing at the factory's product -- and it costs a factory in another layer
// no cooperation from this one, which is the property that section is about.
template <typename Factory>
struct FactoryProduct {
  typedef decltype(std::declval<Factory&>().create(
      std::declval<const support::ConfigTree&>())) Type;
};

namespace registry_detail {

// The two failures, formatted once rather than once per instantiation. The
// registry is a template and the text is not, so a second instantiation of the
// template must not be able to produce a second wording of one rejection.
support::Status unknown_name(const std::string& name,
                             const std::vector<std::string>& registered);
support::Status duplicate_name(const std::string& name);

}  // namespace registry_detail

// A registry is a template over the factory interface, so a layer that defines
// its own interface gets a registry for it without this layer knowing the type.
// This layer instantiates it for ComponentFactory; L3 instantiates it for
// model::SmEnvironmentFactory. A registry here that named an L3 type would be
// an upward dependency, and this is the shape that avoids one. spec-03
// section 6.
//
// The registry does not own the factories. A factory is registered by pointer
// and outlives the registry, which is what lets a factory be a member of the
// object that registers it rather than a heap allocation the registry must
// account for.
//
// Selection is by configuration and never by build flag: every fidelity level of
// every component is compiled into every build, so a configuration naming a
// component nobody has run since it was written still links and its tests still
// run. DR-0003's gate is unreadable if the mechanism set depends on how the
// binary was compiled.
template <typename Factory>
class Registry {
 public:
  Registry() : entries_() {}

  // A second registration of one name is a failure and not a replacement: two
  // implementations under one name means a configuration naming it does not say
  // which was built.
  support::Status register_factory(const std::string& name, Factory* factory) {
    typename std::vector<Entry>::iterator at =
        std::lower_bound(entries_.begin(), entries_.end(), name, entry_precedes);
    if (at != entries_.end() && at->name == name) {
      return registry_detail::duplicate_name(name);
    }
    Entry entry;
    entry.name = name;
    entry.factory = factory;
    entries_.insert(at, entry);
    return support::Status::ok();
  }

  // out is untouched unless this returns ok, so a caller that ignores the
  // Status reads what it initialised rather than a product the registry did not
  // build.
  support::Status create(const std::string& name, const support::ConfigTree& config,
                         typename FactoryProduct<Factory>::Type* out) const {
    typename std::vector<Entry>::const_iterator at =
        std::lower_bound(entries_.begin(), entries_.end(), name, entry_precedes);
    if (at == entries_.end() || at->name != name) {
      // The detail lists what is registered. A configuration that silently fell
      // back to a default would make a typo look like a result, and a rejection
      // that did not list the alternatives would make it look like a defect.
      return registry_detail::unknown_name(name, registered_names());
    }
    *out = at->factory->create(config);
    return support::Status::ok();
  }

  // Lexicographic, so a caller comparing two runs compares two lists rather
  // than two orders.
  std::vector<std::string> registered_names() const {
    std::vector<std::string> names;
    names.reserve(entries_.size());
    for (typename std::vector<Entry>::const_iterator it = entries_.begin(); it != entries_.end();
         ++it) {
      names.push_back(it->name);
    }
    return names;
  }

 private:
  struct Entry {
    std::string name;
    Factory* factory;
  };

  static bool entry_precedes(const Entry& entry, const std::string& name) {
    return entry.name < name;
  }

  std::vector<Entry> entries_;  // sorted by name
};

}  // namespace engine
}  // namespace nvarchsim

#endif  // NVARCHSIM_ENGINE_REGISTRY_H
