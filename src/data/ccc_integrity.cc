#include "ccc_reader.h"
#include "ccc_integrity.h"
#include <algorithm>

namespace ccc {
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
