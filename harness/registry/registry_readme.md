# Registry

This folder contains a domain-agnostic, header-only factory registry. It lets
applications discover and construct implementations through an interface
without hard-coding concrete kernel types in the application. The code is in
namespace `harness`; include it with repository-rooted paths:

```cpp
#include <harness/registry/registry.hpp>
#include <harness/registry/registry_listing.hpp>
```

The registry knows nothing about SpMV, KV cache, or any particular kernel
family. Each interface type has its own independent registry.

## Files and responsibilities

### `registry.hpp`

Defines `harness::Registry<Interface>`. `Interface` must have a virtual
destructor. The registry stores a name-to-factory mapping, where each factory
returns a `std::unique_ptr<Interface>`.

Public types:

- `Pointer`: alias for `std::unique_ptr<Interface>`.
- `Factory`: alias for `std::function<Pointer()>`.

Public functions:

- `static Registry& instance()`
  - Input: none.
  - Output: the single registry instance for this `Interface` type.
  - The instance is created on first use; the constructor is private and the
    registry cannot be copied.
- `bool register_factory(std::string name, Factory factory)`
  - Inputs: a registration name and a callable that constructs an implementation.
  - Output: `true` if registered; `false` for an empty name, an empty factory,
    or a duplicate name.
  - Invalid registrations are recorded in the registry's `ErrorLog` rather
    than thrown immediately. The registry will report those errors on later
    calls to `validate()`, `require_nonempty()`, `for_each()`, or `create()`.
- `void validate() const`
  - Input: none.
  - Output: none if no registration errors were recorded; otherwise throws
    `std::logic_error` containing the collected errors.
- `void require_nonempty() const`
  - Input: none.
  - Output: none if the registry is valid and has at least one factory.
    Throws `std::logic_error` if it is invalid or empty. Call this at an
    application's startup to catch missing registrations.
- `std::size_t size() const`
  - Output: number of registered factories. Does not itself validate logged
    errors.
- `bool contains(const std::string& name) const`
  - Input: registration name.
  - Output: whether a factory with that name exists. Does not itself validate
    logged errors.
- `template <typename Visitor> void for_each(Visitor&& visit) const`
  - Input: callable invoked with each registered name as a `const std::string&`.
  - Output: none. Validates first; iteration order is unspecified because the
    backing container is `std::unordered_map`.
- `Pointer create(const std::string& name) const`
  - Input: registration name.
  - Output: a newly constructed object owned by a `std::unique_ptr<Interface>`.
  - Throws `std::out_of_range` if the name is not registered, and
    `std::logic_error` if the factory returns `nullptr`. It also validates
    previously recorded registration errors first. Exceptions thrown by the
    factory itself propagate to the caller.

Factories can capture configuration, so the registry supports both default
construction and configured implementations. A failed registration remains
recorded: subsequent validating operations continue to report it.

### `registry_errors.hpp`

Defines `harness::ErrorLog`, used by the registry to defer errors encountered
during static registration until normal application execution.

- `void add(std::string message)`
  - Input: an error message to append.
  - Output: none.
- `bool empty() const noexcept`
  - Output: whether any messages have been recorded.
- `void throw_if_any(const char *context) const`
  - Input: context label used to identify the validation operation.
  - Output: none if the log is empty. Otherwise throws `std::logic_error` with
    the context followed by each message on its own bullet line.
  - The log is not cleared after reporting, so later validation reports the
    errors again.

### `registry_listing.hpp`

Defines `harness::ordered_names()`, a separate helper for obtaining a stable or
custom ordering without imposing ordering behavior on `Registry`.

- `template <typename Interface, typename Compare> std::vector<std::string>
  ordered_names(const Registry<Interface>& registry, Compare order = {})`
  - Inputs: a registry and an optional sorting comparator.
  - Output: a vector containing all registered names, sorted by the comparator.
  - The default comparator is `std::less<std::string>` (lexicographic,
    case-sensitive order). A custom comparator can provide another ordering.
  - Calls `Registry::for_each()`, so invalid registration errors are reported.

The underlying registry does **not** promise alphabetical or registration
order. Use `ordered_names()` when deterministic listing or benchmark output is
needed.

## Registration and application pattern

Register implementations from their own domain/kernel source files. Registration
uses the generic factory API directly; this folder currently defines no
`REGISTER_KERNEL` macros or domain-specific aliases.

```cpp
const bool example_registered =
    harness::Registry<MyKernelInterface>::instance().register_factory(
        "example",
        []() -> std::unique_ptr<MyKernelInterface> {
            return std::make_unique<ExampleKernel>();
        });
```

Static registration stores invalid-registration errors for later reporting;
check the result where useful, and call `require_nonempty()` or another
validating operation in the application. The application can list and create
entries generically:

```cpp
auto& registry = harness::Registry<MyKernelInterface>::instance();
registry.require_nonempty();
for (const std::string& name : harness::ordered_names(registry)) {
    std::unique_ptr<MyKernelInterface> implementation = registry.create(name);
    // Use the interface without depending on the concrete implementation type.
}
```

The current SpMV example registers `csr_scalar` from
`spmv/src/kernels/csr_scalar.cu`; `spmv/apps/test_correctness.cu` uses
`require_nonempty()`, `ordered_names()`, and `create()`. Its kernel sources are
collected into the `spmv_kernels` OBJECT library so registration code is not
silently omitted by the linker. New domains should define their own interface
and register their implementations without adding domain-specific behavior to
this folder.

## Tests

Focused tests are in `tests/registry/` and are registered by
`tests/CMakeLists.txt`:

- `test_registry.cu` / `registry_harness`: factory registration and creation,
  isolated registries per interface, configured factories, unknown names,
  duplicates, invalid static registrations, empty-registry checks, and
  null-returning factories.
- `test_registry_errors.cu` / `registry_errors_harness`: empty logs and
  aggregation/formatting of multiple errors.
- `test_registry_listing.cu` / `registry_listing_harness`: default ordering,
  custom comparators, and empty listings.

```sh
cmake -S . -B build
cmake --build build --target test_registry -j2
cmake --build build --target test_registry_errors -j2
cmake --build build --target test_registry_listing -j2
ctest --test-dir build -R '^(registry_harness|registry_errors_harness|registry_listing_harness)$' --output-on-failure
```

These tests exercise host-side registry logic; they do not require a GPU at
runtime, though the project configures CUDA and compiles `.cu` test sources.
