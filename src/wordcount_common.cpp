#include "wordcount_common.h"
#include <cctype>

void count_words(const char* text, size_t length,
                 std::unordered_map<std::string, long long>& freq) {
    std::string word;
    for (size_t i = 0; i < length; ++i) {
        unsigned char ch = static_cast<unsigned char>(text[i]);
        if (std::isalnum(ch)) {
            word += static_cast<char>(std::tolower(ch));
        } else {
            if (!word.empty()) {
                ++freq[word];
                word.clear();
            }
        }
    }
    // Handle word at end of buffer (no trailing separator)
    if (!word.empty()) {
        ++freq[word];
    }
}
