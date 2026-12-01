#pragma once

#include <algorithm>
#include <functional>
#include <string>
#include <vector>

#include <harness/registry/registry.hpp>

namespace harness {

// Names in the order given by `order`. The default is alphabetical, which keeps
// benchmark output deterministic. Any other order (shuffled, grouped by family,
// custom ranking) is a different comparator passed here, so nothing is edited.
template <typename Interface, typename Compare = std::less<std::string>>
std::vector<std::string> ordered_names(const Registry<Interface> &registry,
                                       Compare order = Compare{})
{
    std::vector<std::string> result;
    result.reserve(registry.size());
    registry.for_each([&](const std::string &name) { result.push_back(name); });
    std::sort(result.begin(), result.end(), order);
    return result;
}

}  // namespace harness