#pragma once

#include <algorithm>
#include <functional>
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <vector>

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

    // Invalid registrations are deferred and reported by validate(), names(),
    // or create(), so static registration does not throw before main().
    bool register_factory(std::string name, Factory factory)
    {
        std::lock_guard<std::mutex> lock(mutex_);

        if (name.empty()) {
            registration_errors_.push_back(
                "kernel registration name cannot be empty");
            return false;
        }
        if (!factory) {
            registration_errors_.push_back(
                "kernel registration factory cannot be empty");
            return false;
        }

        const auto inserted = factories_.emplace(name, std::move(factory));
        if (!inserted.second) {
            registration_errors_.push_back(
                "duplicate kernel registration name '" + name + "'");
            return false;
        }
        return true;
    }

    void validate() const
    {
        std::lock_guard<std::mutex> lock(mutex_);
        validate_locked();
    }

    std::vector<std::string> names() const
    {
        std::lock_guard<std::mutex> lock(mutex_);
        validate_locked();

        std::vector<std::string> result;
        result.reserve(factories_.size());
        for (const auto &entry : factories_) {
            result.push_back(entry.first);
        }
        std::sort(result.begin(), result.end());
        return result;
    }

    Pointer create(const std::string &name) const
    {
        Factory factory;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            validate_locked();

            const auto entry = factories_.find(name);
            if (entry == factories_.end()) {
                std::ostringstream message;
                message << "no kernel registered as '" << name << "'";
                if (!factories_.empty()) {
                    message << "; available kernels: ";
                    bool first = true;
                    for (const auto &candidate : factories_) {
                        if (!first) {
                            message << ", ";
                        }
                        message << candidate.first;
                        first = false;
                    }
                }
                throw std::out_of_range(message.str());
            }
            factory = entry->second;
        }

        Pointer kernel = factory();
        if (!kernel) {
            throw std::logic_error(
                "kernel factory for '" + name + "' returned nullptr");
        }
        return kernel;
    }

private:
    Registry() = default;

    void validate_locked() const
    {
        if (registration_errors_.empty()) {
            return;
        }

        std::ostringstream message;
        message << "invalid kernel registry:";
        for (const std::string &error : registration_errors_) {
            message << "\n - " << error;
        }
        throw std::logic_error(message.str());
    }

    mutable std::mutex mutex_;
    std::unordered_map<std::string, Factory> factories_;
    std::vector<std::string> registration_errors_;
};

namespace detail {

template <typename Interface, typename Kernel>
bool register_kernel(const char *name)
{
    static_assert(std::is_base_of<Interface, Kernel>::value,
                  "registered kernel must derive from its registry interface");
    static_assert(std::is_default_constructible<Kernel>::value,
                  "REGISTER_KERNEL requires a default-constructible kernel; "
                  "use register_factory for configured kernels");

    return Registry<Interface>::instance().register_factory(
        name, [] { return std::make_unique<Kernel>(); });
}

}  // namespace detail
}  // namespace harness

#define HARNESS_DETAIL_JOIN_IMPL(a, b) a##b
#define HARNESS_DETAIL_JOIN(a, b) HARNESS_DETAIL_JOIN_IMPL(a, b)

#define REGISTER_KERNEL(Interface, Kernel)                                  \
    namespace {                                                             \
    [[maybe_unused]] const bool HARNESS_DETAIL_JOIN(                        \
        harness_kernel_registration_, __COUNTER__) =                       \
        ::harness::detail::register_kernel<Interface, Kernel>(#Kernel);     \
    }

#define REGISTER_KERNEL_NAMED(Interface, Name, Kernel)                      \
    namespace {                                                             \
    [[maybe_unused]] const bool HARNESS_DETAIL_JOIN(                        \
        harness_kernel_registration_, __COUNTER__) =                       \
        ::harness::detail::register_kernel<Interface, Kernel>(Name);        \
    }
