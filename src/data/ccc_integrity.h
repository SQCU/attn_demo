#pragma once
#include <CommonCrypto/CommonDigest.h>
#include <string>
#include "ccc_reader.h"

namespace ccc {
// The immutable receipt format predates the short transport.
std::string identity(std::span<const Word> ids);
// Independent of how the same byte stream was divided into deliveries.
class Digest {
    CC_SHA256_CTX context;
public:
    Digest();
    void append(const void* p,size_t n);
    std::string finish();
};
} // namespace ccc
