// All raw trigram occurrences, including headers and intermediate digits.
// One four-word membership row per observed pair and third-symbol high byte.
// These are exact integer tuples. A hash collision cannot make a match.
#include <array>
#include <bit>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <zlib.h>

using U = uint64_t;
using Row = std::array<U,4>;
using Set = std::unordered_map<U,Row>;

Set trigrams(const std::string& path, const Set& reference, U& total, U& seen) {
    gzFile file = gzopen(path.c_str(),"rb"); // Also reads uncompressed uint16 files.
    if (!file) throw std::runtime_error(path);
    std::array<uint16_t,65536> buffer;
    Set found;
    uint32_t history = 0;
    U n = 0;
    for (;;) {
        int bytes = gzread(file,buffer.data(),sizeof(buffer));
        if (bytes<0 || bytes%2) throw std::runtime_error(path);
        if (!bytes) break;
        for (int i=0; i<bytes/2; ++i) {
            unsigned token = buffer[i];
            if (n++>=2) {
                auto key = (U(history)<<8)|(token>>8);
                unsigned word = (token>>6)&3;
                U bit = U(1)<<(token&63);
                found[key][word] |= bit;
                auto hit = reference.find(key);
                seen += hit!=reference.end() && (hit->second[word]&bit);
                ++total;
            }
            history = (history<<16)|token;
        }
    }
    if (gzclose(file)!=Z_OK) throw std::runtime_error(path);
    return found;
}

int main(int argc,char** argv) {
    if (argc!=3) return 2;
    std::cout << "scene\tkind\tref\tview\ttriples\tmatched\tdistinct\tsharedDistinct\n";
    for (bool movie : {false,true}) {
        auto name = [&](std::string key) {
            return std::string(argv[2])+"/"+key+(movie?".u16.gz":".u16");
        };
        U n=0,seen=0;
        Set full=trigrams(name("full"),{},n,seen),a;
        auto count = [&](const Set& ref,const char* tag,const char* view) {
            U total=0,hit=0,distinct=0,shared=0;
            auto found=trigrams(name(view),ref,total,hit);
            for (const auto& [key,row] : found) {
                auto p=ref.find(key);
                for (unsigned i=0;i<row.size();++i) {
                    distinct += std::popcount(row[i]);
                    if (p!=ref.end()) shared += std::popcount(row[i]&p->second[i]);
                }
            }
            std::cout << argv[1] << (movie?"\tmovie\t":"\tjpeg\t") << tag << '\t' << view
                      << '\t' << total << '\t' << hit << '\t' << distinct << '\t' << shared << '\n';
            return found;
        };
        a=count(full,"full","a");
        count(full,"full","b");
        count(a,"a","b");
    }
}
