#ifndef WORDCOUNT_COMMON_H
#define WORDCOUNT_COMMON_H

#include <cstddef>
#include <string>
#include <unordered_map>

// Count words in a text buffer. Words are sequences of alphanumeric characters;
// all other characters are treated as separators. Letters are lowercased.
// Results are accumulated into freq (not cleared before use).
void count_words(const char* text, size_t length,
                 std::unordered_map<std::string, long long>& freq);

#endif // WORDCOUNT_COMMON_H
