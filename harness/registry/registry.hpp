#pragma once

#include <cstddef>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <unordered_map>

#include <harness/registry/registry_errors.hpp>

namespace harness {

template <typename Interface>
class Registry {
    static_assert(std::has_virtual_destructor<Interface>::value,
                  "Registry interface must have a virtual destructor");

public:
    using Pointer = std::unique_ptr<Interface>;
    using Factory = std::function<Pointer()>;

    static Registry &instance()
    {
        static Registry registry;
        return registry;
    }

    Registry(const Registry &) = delete;
    Registry &operator=(const Registry &) = delete;

    // Never throws: static registration runs before main(). Problems are logged
    // and reported later by validate(), require_nonempty(), for_each() or create().
    bool register_factory(std::string name, Factory factory)
    {
        if (name.empty()) {
            errors_.add("registration name cannot be empty");
            return false;
        }
        if (!factory) {
            errors_.add("factory for '" + name + "' cannot be empty");
            return false;
        }
        if (!factories_.emplace(name, std::move(factory)).second) {
            errors_.add("duplicate registration name '" + name + "'");
            return false;
        }
        return true;
    }

    void validate() const { errors_.throw_if_any("invalid registry"); }

    // Call at the top of every app's main(): fails loudly if the linker dropped
    // every registration, instead of silently running zero entries.
    void require_nonempty() const
    {
        validate();
        if (factories_.empty()) {
            throw std::logic_error(
                "registry is empty (check that registrations are in an OBJECT library)");
        }
    }

    std::size_t size() const { return factories_.size(); }

    bool contains(const std::string &name) const { return factories_.count(name) != 0; }

    // Visits every registered name. Order is unspecified on purpose: ordering is
    // not this class's job (see registry_listing.hpp).
    template <typename Visitor>
    void for_each(Visitor &&visit) const
    {
        validate();
        for (const auto &entry : factories_) visit(entry.first);
    }

    Pointer create(const std::string &name) const
    {
        validate();

        const auto entry = factories_.find(name);
        if (entry == factories_.end()) {
            throw std::out_of_range("nothing registered as '" + name + "'");
        }

        Pointer object = entry->second();
        if (!object) {
            throw std::logic_error("factory for '" + name + "' returned nullptr");
        }
        return object;
    }

private:
    Registry() = default;

    std::unordered_map<std::string, Factory> factories_;
    ErrorLog errors_;
};

}  // namespace harness