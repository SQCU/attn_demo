#pragma once
// Reversible content marking after Land (2026). UTF-8 never contains
// F5..F9. Escape those literal octets in a byte-valued string as well.
// Case folding is allowed only when its inverse is known for that scalar.
#include <Python.h>
#include <cstdint>
#include <string>
#include <string_view>
#include <algorithm>
#include <stdexcept>

namespace land {
using View=std::string_view;
enum : uint8_t { bow=245, eow, shift, caps, escape };
enum Kind { word, punct, other };

inline uint32_t scalar(View s,size_t& i) {
    const uint8_t b=s[i++];
    if (b<128) return b;
    const unsigned n=b<194 || b>244 ? 0 : b<224 ? 1 : b<240 ? 2 : 3;
    if (!n || n>s.size()-i) return 0x110000;
    uint32_t c=b & ((1u<<(6-n))-1);
    for (unsigned j=0;j<n;++j) {
        uint8_t x=s[i+j];
        if ((x&192)!=128) return 0x110000;
        c=(c<<6)|(x&63);
    }
    if ((n==2 && c<2048) || (n==3 && c<65536) ||
        (c>=0xd800 && c<=0xdfff) || c>0x10ffff) return 0x110000;
    i+=n;
    return c;
}

inline void put(std::string& out,uint32_t c) {
    if (c<128) {out+=char(c); return;}
    int count=c<2048 ? 1 : c<65536 ? 2 : 3;
    out+=char((count==1 ? 192 : count==2 ? 224 : 240) | (c>>(6*count)));
    while (count) out+=char(128 | ((c>>(6*--count))&63));
}

inline Kind kind(uint32_t c) {
    if (c>=0x10000 || (c>=0x3400 && c<=0x4dbf) || (c>=0x4e00 && c<=0x9fff)
        || (c>=0xf900 && c<=0xfaff) || (c>=0xac00 && c<=0xd7a3)
        || c==0x3005 || c==0x3006 || (c>=0x3031 && c<=0x3035)
        || c==0x303b || c==0x303c) return other;
    if (Py_UNICODE_ISALPHA(c)) return word;
    if (c>32 && c<127 && !(c>='0' && c<='9')) return punct;
    return other;
}

inline std::string mark(View s,bool capscode) {
    std::string out;
    out.reserve(s.size());
    bool space=false,apostrophe=false;
    for (size_t i=0;i<s.size();) {
        size_t a=i;
        auto c=scalar(s,i);
        auto role=kind(c);
        if (role==other) {
            apostrophe=false;
            if (uint8_t(s[a])>=bow && uint8_t(s[a])<=escape) out+=char(escape);
            out.append(s.substr(a,i-a));
            continue;
        }
        bool title=Py_UNICODE_ISUPPER(c);
        bool all=capscode;
        size_t length=0;
        for (;;) {
            uint32_t lower=Py_UNICODE_TOLOWER(c);
            bool upper=Py_UNICODE_ISUPPER(c);
            bool invertible=upper && lower!=c && uint32_t(Py_UNICODE_TOUPPER(lower))==c;
            title &= length ? !upper : invertible;
            all &= invertible;
            ++length;
            if (i==s.size()) break;
            size_t next=i;
            c=scalar(s,next);
            if (kind(c)!=role) break;
            i=next;
        }
        auto run=s.substr(a,i-a);
        bool contracted=apostrophe && (run=="s" || run=="t" || run=="d" ||
                         run=="m" || run=="ll" || run=="re" || run=="ve");
        apostrophe=run=="'";
        bool left=(role==word && !contracted) || (a && s[a-1]==' ');
        bool right=role==word || (i<s.size() && s[i]==' ');
        if (space && left) out.pop_back();  // the unique inter-run space
        space=false;
        all &= length>=4;
        if (all || title) out+=char(all ? caps : shift);
        if (left) out+=char(bow);
        if (title || all) {
            size_t j=a;
            do {put(out,Py_UNICODE_TOLOWER(scalar(s,j)));} while (all && j<i);
            out.append(s.substr(j,i-j));
        } else out.append(s.substr(a,i-a));
        if (right) out+=char(eow);
        if (right && i+1<s.size() && s[i]==' ') {
            size_t k=i+1;
            space=kind(scalar(s,k))!=other;
        }
    }
    return out;
}

// One marked leaf may span arbitrarily many transport fragments. Its
// decoded byte count is known from the support. Never allocate that count
// on faith. Leave at most one UTF-8 prefix or open escape to the caller.
struct Unmarker {
    size_t count;
    std::string out;
    bool end=false,one=false,all=false,last_word=false,done=false;
    explicit Unmarker(size_t n):count(n) {}

    size_t read(View s,size_t i) {
        if (done || i>s.size()) throw std::invalid_argument("string offset");
        while (i<s.size() && out.size()<count) {
            uint8_t b=s[i];
            if (b==shift || b==caps) {
                one=b==shift; all=b==caps; ++i; continue;
            }
            if (b==bow) {
                if (end) out+=' ';
                end=false; ++i; continue;
            }
            if (b==eow) {end=true; one=all=false; ++i; continue;}
            end=false;
            if (b==escape) {
                if (i+1==s.size()) {
                    if (count!=View::npos) return i;
                    throw std::invalid_argument("open byte escape");
                }
                out+=s[i+1]; i+=2;
                last_word=false;
                continue;
            }
            // A raw leaf may end in an incomplete UTF-8 sequence. Only an
            // explicit case marker can change the decoded scalar's width.
            size_t left=count-out.size();
            size_t width=b<194 || b>244 ? 1 : b<224 ? 2 : b<240 ? 3 : 4;
            if (count!=View::npos && width>s.size()-i && (one || all || width<=left))
                return i;
            auto window=s;
            if (!one && !all && left<s.size()-i) window=s.substr(0,i+left);
            size_t j=i;
            uint32_t c=scalar(window,i);
            last_word=kind(c)==word;
            if ((one || all) && last_word) put(out,Py_UNICODE_TOUPPER(c));
            else out.append(s.substr(j,i-j));
            one=false;
        }
        if (count!=View::npos) {
            if (out.size()<count) return i;
            if (out.size()>count) throw std::invalid_argument("overlong marked leaf");
            if (last_word) {
                if (i==s.size()) return i;
                if (uint8_t(s[i])!=eow) throw std::invalid_argument("missing end of word");
                ++i;
            }
        }
        done=true;
        return i;
    }
};
} // namespace land
