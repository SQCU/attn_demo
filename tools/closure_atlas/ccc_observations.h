#pragma once
#include "piece_engine.h"
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <set>

namespace observations {
namespace fs = std::filesystem;
using std::string;
using std::array;
using enclosure::Session;
using enclosure::Shape;
using enclosure::U;
using Words = vector<Id>;
using Prefix = std::optional<Words>;
using Bodies = std::map<unsigned,string>;
constexpr Id end = UINT32_MAX; // observation in the table, never sent
constexpr U gap = enclosure::Cursor::none;

struct Table {
    std::ofstream file;
    Table(const fs::path& path, const char* fields):file(path) {
        file.exceptions(std::ios::failbit | std::ios::badbit);
        file<<fields<<'\n';
    }
    template<class T,class... Ts> void operator()(const T& head,const Ts&... tail) {
        file<<head;
        ((file<<'\t'<<tail),...);
        file<<'\n';
    }
};
template<class Range> string show(const Range& data) {
    string text;
    for (auto v:data) {
        if (!text.empty()) text+=',';
        text+=std::to_string(v);
    }
    return text.empty()?"-":text;
}

inline std::span<const uint8_t> bytes(Bytes s) {
    return {reinterpret_cast<const uint8_t*>(s.data()),s.size()};
}

struct Lexicon {
    string name;
    vector<string> word;
    vector<double> logp;
    array<vector<Id>,256> first;
    explicit Lexicon(string method,const fs::path& file):name(method) {
        if (method=="mingram") {
            std::ifstream in(file,std::ios::binary);
            in.exceptions(std::ios::badbit|std::ios::failbit);
            auto get=[&]<class T>() {
                T x;
                in.read(reinterpret_cast<char*>(&x),sizeof(x));
                return x;
            };
            if (get.operator()<array<char,5>>()!=array<char,5>{'C','C','V','1',2})
                throw invalid_argument("expected a CCV1 MinGram table");
            auto n=get.operator()<Id>();
            while (n--) {
                auto len=get.operator()<Id>();
                logp.push_back(get.operator()<double>());
                word.emplace_back(len,0);
                in.read(word.back().data(),len);
            }
        } else {
            for (unsigned i=0;i<256;++i) word.emplace_back(1,char(i));
            if (method!="literal") for (unsigned i=0;i<4;++i)
                word.push_back({char(i>>1),char(i&1)});
            logp.resize(word.size());
            if (method=="scored-pairs") for (int i=0;i<4;++i) logp[256+i]=-i;
        }
        for (Id j=0;j<word.size();++j) first[uint8_t(word[j].at(0))].push_back(j);
    }
};

inline string expand(const Pieces& p,const Words& v) {
    Bytes text(reinterpret_cast<const char*>(v.data()),v.size()*sizeof(Id));
    string result(p.expanded_length(text),0);
    p.expand(result.data(),text);
    return result;
}

} // namespace observations
