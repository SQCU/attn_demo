#include "ccc_integrity.h"
#include <algorithm>
#include <array>
#include <fstream>

namespace ccc {
std::string spelling_identity(const std::string& file) {
    if (file=="-") return "atoms";
    std::ifstream input(file,std::ios::binary);
    std::array<char,16384> buffer;
    Digest sum;
    while (input) {
        input.read(buffer.data(),buffer.size());
        sum.append(buffer.data(),input.gcount());
    }
    if (!input.eof()) throw std::runtime_error("cannot identify dictionary");
    return sum.finish();
}
std::string identity(std::span<const Word> ids) {
    std::array<uint32_t,4096> wide;
    Digest sum;
    while (!ids.empty()) {
        auto n=std::min(ids.size(),wide.size());
        std::copy_n(ids.begin(),n,wide.begin());
        sum.append(wide.data(),n*sizeof(uint32_t));
        ids=ids.subspan(n);
    }
    return sum.finish();
}
Digest::Digest() {CC_SHA256_Init(&context);}
void Digest::append(const void* p,size_t n) {
    while (n) {
        auto m=CC_LONG(std::min<size_t>(n,UINT32_MAX));
        CC_SHA256_Update(&context,p,m);
        p=static_cast<const char*>(p)+m;
        n-=m;
    }
}
std::string Digest::finish() {
    uint8_t hash[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256_Final(hash,&context);
    const char* symbols="0123456789abcdef";
    std::string s;
    for (auto b:hash) {s+=symbols[b>>4];s+=symbols[b&15];}
    return s;
}
std::string digest(const void* p,size_t n) {
    Digest stream;
    stream.append(p,n);
    return stream.finish();
}
} // namespace ccc
