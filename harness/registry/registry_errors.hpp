#pragma once

#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace harness {

// Collects problems found during static registration, where throwing is unsafe.
class ErrorLog {
public:
    void add(std::string message) { messages_.push_back(std::move(message)); }
    bool empty() const noexcept { return messages_.empty(); }

    void throw_if_any(const char *context) const
    {
        if (messages_.empty()) return;
        std::ostringstream out;
        out << context << ":";
        for (const std::string &m : messages_) out << "\n - " << m;
        throw std::logic_error(out.str());
    }

private:
    std::vector<std::string> messages_;
};

}  // namespace harness