#pragma once
#include <CommonCrypto/CommonDigest.h>
#include <string>

namespace ccc {
// Independent of how the same byte stream was divided into deliveries.
class Digest {
    CC_SHA256_CTX context;
public:
    Digest();
    void append(const void* p,size_t n);
    std::string finish();
};
} // namespace ccc
