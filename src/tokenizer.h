/**
 * Implementation of GPT-2 tokenizer based on code obtained from https://github.com/iangitonga/minchatgpt.cpp
 * Optimized: O(1) vector decode, flat unordered_map lookup, precompiled regex (~10 MB less RAM).
 */

#pragma once

#include <cstdint>
#include <cstdio>
#include <string>
#include <unordered_map>
#include <vector>
#include <fstream>
#include <regex>

namespace gten
{

class GPT2Tokenizer
{
public:
    GPT2Tokenizer() : re_(pat_) {}

    GPT2Tokenizer(std::ifstream& fin) : re_(pat_)
    {
        id_to_token_.resize(n_vocab_);
        token_to_id_.reserve(n_vocab_ * 2);

        std::string word;
        for (int i = 0; i < n_vocab_; i++)
        {
            uint32_t len;
            fin.read((char *) &len, sizeof(len));

            word.resize(len);
            fin.read((char *) word.data(), len);

            token_to_id_.emplace(word, i);
            id_to_token_[i] = std::move(word);
        }
    }

    GPT2Tokenizer& operator=(gten::GPT2Tokenizer &&rhs)
    {
        if (this != &rhs) {
            token_to_id_ = std::move(rhs.token_to_id_);
            id_to_token_ = std::move(rhs.id_to_token_);
        }
        return *this;
    }

    const std::string &decode(const int32_t token_id) const {
        static const std::string empty;
        if (token_id < 0 || token_id >= (int32_t)id_to_token_.size()) return empty;
        return id_to_token_[token_id];
    }

    std::vector<int32_t> encode(const std::string &text) const {
        std::vector<std::string> words;

        auto begin = std::sregex_iterator(text.begin(), text.end(), re_);
        auto end   = std::sregex_iterator();
        for (auto it = begin; it != end; ++it) {
            words.push_back(it->str());
        }

        std::vector<int32_t> tokens;
        tokens.reserve(words.size() * 2);
        for (const auto &word : words)
        {
            if (word.empty()) continue;

            int i = 0;
            int n = (int)word.size();
            while (i < n) {
                int j = n;
                while (j > i)
                {
                    auto it = token_to_id_.find(word.substr(i, j - i));
                    if (it != token_to_id_.end()) {
                        tokens.push_back(it->second);
                        i = j;
                        break;
                    }
                    --j;
                }
                if (i == n)
                    break;
                if (j == i)
                {
                    auto sub = word.substr(i, 1);
                    auto it = token_to_id_.find(sub);
                    if (it != token_to_id_.end())
                        tokens.push_back(it->second);
                    else
                        fprintf(stderr, "%s: unknown token '%s'\n", __func__, sub.c_str());
                    ++i;
                }
            }
        }

        return tokens;
    }

private:
    static constexpr int32_t n_vocab_ = 50257;
    static constexpr const char* pat_ = R"('s|'t|'re|'ve|'m|'ll|'d| ?[[:alpha:]]+| ?[[:digit:]]+| ?[^\s[:alpha:][:digit:]]+|\s+(?!\S)|\s+)";
    std::regex re_;
    std::unordered_map<std::string, int32_t> token_to_id_;
    std::vector<std::string> id_to_token_;
};

} // namespace gten
