// Offline files used by acquisition and comparison. The serving path
// reads its ranges with the persistent Metal queue in ccc_reader.mm.
#pragma once
#include "ccc_catalog.h"
#include <atomic>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>

namespace ccc::files {
namespace fs=std::filesystem;
struct Map {
    size_t size;
    char* p;
    explicit Map(const fs::path& file,size_t create=0) {
        int fd=::open(file.c_str(),create?(O_CREAT|O_RDWR|O_EXCL):O_RDONLY,0600);
        if (fd<0) throw std::runtime_error("cannot open "+file.string());
        if (create && ftruncate(fd,off_t(create))) {
            ::close(fd);
            throw std::runtime_error("cannot size output");
        }
        size=create?create:fs::file_size(file);
        p=static_cast<char*>(mmap(nullptr,size,create?(PROT_READ|PROT_WRITE):PROT_READ,
                                  create?MAP_SHARED:MAP_PRIVATE,fd,0));
        ::close(fd);
        if (p==MAP_FAILED) throw std::runtime_error("cannot map "+file.string());
    }
    Map(Map&&)=delete;
    ~Map() {munmap(p,size);}
    View part(size_t start,size_t n) const {
        if (start>size || n>size-start) throw std::invalid_argument("incomplete archive");
        return {p+start,n};
    }
};

template<class F>
void visit(U jobs,size_t n,F work) {
    if (!jobs || jobs>64) throw std::invalid_argument("expected 1..64 workers");
    std::atomic<size_t> next=0;
    std::vector<std::exception_ptr> errors(jobs);
    std::vector<std::thread> pool;
    pool.reserve(jobs);
    auto worker=[&](size_t i) {
        try {
            for (;;) {
                auto j=next.fetch_add(1,std::memory_order_relaxed);
                if (j>=n) return;
                work(j);
            }
        } catch (...) {errors[i]=std::current_exception();}
    };
    try {
        for (U i=1;i<jobs;++i) pool.emplace_back(worker,i);
        worker(0);
    } catch (...) {
        for (auto& t:pool) t.join();
        throw;
    }
    for (auto& t:pool) t.join();
    for (auto e:errors) if (e) std::rethrow_exception(e);
}

struct Ranges {
    Catalog index;
    std::vector<std::unique_ptr<Map>> bytes;
    Ranges(const fs::path& manifest,const fs::path& data,View kind="-")
        :index({Bytes(kind),manifest.string(),data.string()}) {
        for (const auto& b:index.blobs) bytes.push_back(std::make_unique<Map>(b.path));
    }
    size_t size() const {return index.items.size();}
    View operator[](size_t i) const {
        const auto& m=index.items.at(i);
        return bytes[m.set]->part(m.offset,m.size);
    }
    std::span<const Word> ids(size_t i) const {
        auto v=(*this)[i];
        if (v.size()%sizeof(Word) || index.items[i].offset%alignof(Word))
            throw std::invalid_argument("incomplete ID range");
        return {reinterpret_cast<const Word*>(v.data()),v.size()/sizeof(Word)};
    }
};
} // namespace ccc::files
