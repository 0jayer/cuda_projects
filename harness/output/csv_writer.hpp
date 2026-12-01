#pragma once

#include <iomanip>
#include <ios>
#include <iterator>
#include <limits>
#include <locale>
#include <ostream>
#include <sstream>
#include <string>
#include <string_view>
#include <type_traits>

namespace harness {

inline std::string escape_csv_field(std::string_view field)
{
    const bool needs_quotes = field.find_first_of(",\"\r\n") != std::string_view::npos;
    if (!needs_quotes) {
        return std::string(field);
    }

    std::string escaped;
    escaped.push_back('"');
    for (const char character : field) {
        if (character == '"') {
            escaped.push_back('"');
        }
        escaped.push_back(character);
    }
    escaped.push_back('"');
    return escaped;
}

template <typename T>
void write_csv_field(std::ostream &output, const T &value)
{
    std::ostringstream formatted;
    formatted.imbue(std::locale::classic());

    using Value = typename std::decay<T>::type;
    if constexpr (std::is_floating_point<Value>::value) {
        formatted << std::setprecision(std::numeric_limits<Value>::max_digits10);
    }
    formatted << value;
    if (!formatted) {
        throw std::ios_base::failure("failed to format CSV field");
    }

    output << escape_csv_field(formatted.str());
}

template <typename InputIt>
std::ostream &write_csv_row(std::ostream &output, InputIt first, InputIt last)
{
    if (first != last) {
        write_csv_field(output, *first);
        ++first;
        for (; first != last; ++first) {
            output.put(',');
            write_csv_field(output, *first);
        }
    }
    output.put('\n');
    return output;
}

template <typename Range>
std::ostream &write_csv_row(std::ostream &output, const Range &fields)
{
    using std::begin;
    using std::end;
    return write_csv_row(output, begin(fields), end(fields));
}

}  // namespace harness