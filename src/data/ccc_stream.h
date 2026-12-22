#pragma once
#include "ccc_reader.h"
#include <algorithm>
#include <stdexcept>
#include <thread>

namespace ccc {
struct Document {
    size_t source,document;
};
struct Slice {
    size_t occurrence,first,targets;
    bool last;
};

// Each consumer owns a disjoint slot interval in a shared Service. It can
// advance independently. Source order is fixed before work is submitted.
// No barrier or service restart occurs at an update or a context boundary.
class Stream {
    struct Page {Tape tape;bool pending=false;};
    Service& service;
    unsigned base;
    std::vector<Page> pages;
    std::span<const Document> order;
    std::span<Receipt> log;
    size_t cursor=0,first=0;
    void issue(size_t i) {
        auto [s,d]=order[i];
        auto j=i%pages.size();
        auto& p=pages[j];
        service.submit(base+j,{s,d,0,{},log.empty()?nullptr:&log[i],0,&p.tape},Route::stream);
        p.pending=true;
    }
    bool acquire(unsigned j) {
        auto& p=pages[j];
        if (!p.pending) return true;
        p.pending=false;
        if (service.take(base+j)) return true;
        p.pending=true;
        return false;
    }
public:
    Stream(Service& s,unsigned slot,unsigned count):service(s),base(slot),pages(count) {
        if (!count) throw std::invalid_argument("empty source slot interval");
    }
    Stream(const Stream&)=delete;
    ~Stream() {
        // On an early exit finish writes before releasing the target storage.
        for (unsigned j=0;j<pages.size();++j) {
            try {while (!acquire(j)) std::this_thread::yield();}
            catch (...) {} // take has already retired the failed slot.
        }
    }
    bool done() const {return cursor==order.size();}
    // Input spans live through consumption. Start another list after done().
    void start(std::span<const Document> inputs,std::span<Receipt> receipts={}) {
        if (!done() || (!receipts.empty() && receipts.size()!=inputs.size()))
            throw std::invalid_argument("need a free interval and one receipt per requested document");
        order=inputs;
        log=receipts;
        cursor=first=0;
        for (size_t i=0;i<std::min(order.size(),pages.size());++i) issue(i);
    }
    // A successful read emits [n+1 IDs][n scopes]. The caller can cap n at
    // the remaining space in an update. No prediction spans two documents.
    // A zero count means the next tape is in flight or the list is complete.
    Slice poll(std::span<Word> out) {
        if (out.size()<stride(1)) return {};
        while (!done()) {
            auto j=cursor%pages.size();
            if (!acquire(j)) break;
            auto& tape=pages[j].tape;
            const size_t left=tape.ids.size()-first-1;
            size_t n=std::min(left,(out.size()-1)/2);
            Slice result{cursor,first,n,n==left};
            if (n) tape.read(first,out.first(stride(n)));
            first+=n;
            if (result.last) {
                if (cursor+pages.size()<order.size()) issue(cursor+pages.size());
                ++cursor;
                first=0;
            }
            if (n) return result;
        }
        return {};
    }
};
} // namespace ccc
