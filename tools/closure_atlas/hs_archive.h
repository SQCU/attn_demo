#ifndef HS_ARCHIVE_COUNTS_H
#define HS_ARCHIVE_COUNTS_H
#include "clodtok.h"
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string_view>

// Aggregate positions and distinct types with the same predicate. Calling
// this on text is a semantic choice. Binary f5 and f6 are ordinary bytes.
namespace hs {
using namespace cca;
using Bytes = std::span<const U8>;
using Buffer = std::vector<U8>;
namespace fs = std::filesystem;

inline Buffer read(const fs::path& name) {
  Buffer data(fs::file_size(name));
  std::ifstream file(name,std::ios::binary);
  file.exceptions(std::ios::badbit|std::ios::failbit);
  file.read(reinterpret_cast<char*>(data.data()),data.size());
  return data;
}
template<class F> void fields(Bytes data, F visit) {
  size_t lo=0;
  for (size_t i=0; i<data.size(); ++i) if (!data[i]) {
    visit(data.subspan(lo,i-lo));
    lo=i+1;
  }
  if (lo!=data.size()) throw std::runtime_error("incomplete text field");
}
struct Counts {
  U64 n=0, octets=0, multi=0, bow=0, eow=0, both=0, shift=0, caps=0;
  U64 bow_alone=0, eow_alone=0, boundary_content=0, marker_content=0, markers_only=0;
  U64 merged_markers=0, crossing=0, b_count=0, e_count=0, markup=0, markup_content=0;
  U64 markup_merged=0,markup_with_land=0;

  void add(Bytes w, U64 count=1, bool tags=false,bool marks=true) {
    bool b=false,e=false,s=false,c=false,payload=false,after=false,cross=false,tag=false;
    for (U8 x : w) {
      if (marks && x==kLandBow) { b=true; cross|=after; b_count+=count; }
      else if (marks && x==kLandEow) { e=after=true; e_count+=count; }
      else if (marks && x==kLandShift) s=true;
      else if (marks && x==kLandCaps) c=true;
      else if (tags && x>=0xfa) tag=true;
      else payload=true;
    }
    const bool mark=b||e||s||c;
    n+=count;
    octets+=count*w.size();
    multi+=count*(w.size()>1);
    bow+=count*b; eow+=count*e; both+=count*(b&&e);
    shift+=count*s; caps+=count*c;
    bow_alone+=count*(b&&w.size()==1);
    eow_alone+=count*(e&&w.size()==1);
    boundary_content+=count*((b||e)&&payload);
    marker_content+=count*(mark&&payload);
    markers_only+=count*(mark&&!payload&&!tag);
    merged_markers+=count*(mark&&w.size()>1);
    crossing+=count*cross;
    markup+=count*tag;
    markup_content+=count*(tag&&payload);
    markup_merged+=count*(tag&&w.size()>1);
    markup_with_land+=count*(tag&&mark);
  }
  static void header(std::ostream& o) {
    o<<"book\tview\tunit\tn\texpansion_bytes\tmultibyte\tbow\teow\tboth\tshift\tcaps"
        "\tbow_alone\teow_alone\tboundary_content\tmarker_content\tmarkers_only"
        "\tmerged_markers\teow_before_bow\tbow_occurrences\teow_occurrences\tmarkup\tmarkup_content\tmarkup_merged\tmarkup_with_land\n";
  }
  void print(std::ostream& o, std::string_view name, std::string_view view, std::string_view unit) const {
    o<<name<<'\t'<<view<<'\t'<<unit;
    for (auto x : {n,octets,multi,bow,eow,both,shift,caps,bow_alone,eow_alone,
                   boundary_content,marker_content,markers_only,merged_markers,crossing,
                   b_count,e_count,markup,markup_content,markup_merged,markup_with_land}) o<<'\t'<<x;
    o<<'\n';
  }
};
} // namespace hs
#endif // HS_ARCHIVE_COUNTS_H

