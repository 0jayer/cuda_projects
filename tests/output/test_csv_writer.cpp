#include <cstdio>
#include <sstream>
#include <string>
#include <vector>

#include <harness/output/csv_writer.hpp>

namespace {

int failures = 0;

#define EXPECT(condition)                                                       \
    do {                                                                        \
        if (!(condition)) {                                                     \
            std::printf("  FAIL (line %d): %s\n", __LINE__, #condition);        \
            ++failures;                                                         \
        }                                                                       \
    } while (0)

void test_csv_escaping()
{
    EXPECT(harness::escape_csv_field("plain") == "plain");
    EXPECT(harness::escape_csv_field("has,comma") == "\"has,comma\"");
    EXPECT(harness::escape_csv_field("has \"quote\"") == "\"has \"\"quote\"\"\"");
    EXPECT(harness::escape_csv_field("line1\r\nline2") == "\"line1\r\nline2\"");
}

void test_generic_rows_and_numeric_precision()
{
    const std::vector<std::string> headers{"matrix", "kernel", "time_ms"};
    const std::vector<std::string> row{"sample,1", "CSR \"vector\"", "1.25"};

    std::ostringstream output;
    harness::write_csv_row(output, headers);
    harness::write_csv_row(output, row.begin(), row.end());
    EXPECT(output.str() ==
        "matrix,kernel,time_ms\n"
        "\"sample,1\",\"CSR \"\"vector\"\"\",1.25\n");

    std::ostringstream precise_output;
    const std::vector<double> precise_values{1.2345678901234567};
    harness::write_csv_row(precise_output, precise_values);
    EXPECT(precise_output.str() == "1.2345678901234567\n");
}

void test_empty_row()
{
    std::ostringstream output;
    harness::write_csv_row(output, std::vector<int>{});
    EXPECT(output.str() == "\n");
}

}  // namespace

int main()
{
    test_csv_escaping();
    test_generic_rows_and_numeric_precision();
    test_empty_row();

    if (failures == 0) {
        std::printf("all CSV writer tests passed\n");
        return 0;
    }
    std::printf("%d CSV writer check(s) failed\n", failures);
    return 1;
}
