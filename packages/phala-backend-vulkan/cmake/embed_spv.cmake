# Usage: cmake -DINPUT=<file.spv> -DOUTPUT=<header.hpp> -DSYMBOL=<name> -P embed_spv.cmake
file(READ "${INPUT}" hex_data HEX)
string(LENGTH "${hex_data}" hex_len)
math(EXPR word_count "${hex_len} / 8")

set(out "// Auto-generated from ${INPUT}. Do not edit.\n")
string(APPEND out "#pragma once\n#include <cstddef>\n#include <cstdint>\n\n")
string(APPEND out "namespace phala::vk {\n")
string(APPEND out "inline constexpr uint32_t ${SYMBOL}[] = {\n")

math(EXPR last_idx "${word_count} - 1")
foreach(i RANGE 0 ${last_idx})
    math(EXPR off "${i} * 8")
    # Little-endian 32-bit word assembly from raw bytes
    math(EXPR b0_off "${off} + 0")
    math(EXPR b1_off "${off} + 2")
    math(EXPR b2_off "${off} + 4")
    math(EXPR b3_off "${off} + 6")
    string(SUBSTRING "${hex_data}" ${b0_off} 2 b0)
    string(SUBSTRING "${hex_data}" ${b1_off} 2 b1)
    string(SUBSTRING "${hex_data}" ${b2_off} 2 b2)
    string(SUBSTRING "${hex_data}" ${b3_off} 2 b3)
    string(APPEND out "    0x${b3}${b2}${b1}${b0}u,\n")
endforeach()

string(APPEND out "};\n")
string(APPEND out "inline constexpr std::size_t ${SYMBOL}_word_count = sizeof(${SYMBOL}) / sizeof(${SYMBOL}[0]);\n")
string(APPEND out "} // namespace phala::vk\n")

file(WRITE "${OUTPUT}" "${out}")

