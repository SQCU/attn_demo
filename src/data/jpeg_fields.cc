// Only the JPEG reader and writer in Google Brunsli are used. The patch
// exposes marker payload ranges and one live block of sequential entropy.
#ifdef CCC_NATIVE
#include "enclosure_declaration.h"
#else
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
namespace py = pybind11;
#endif
#include <brunsli/jpeg_data_reader.h>
#include <brunsli/jpeg_data_writer.h>
#include "enclosure_frequency.h"
#include "enclosure_block.h"

using namespace enclosure;
using Ranges = std::vector<std::pair<size_t,size_t>>;

namespace brunsli {
bool ReadFields(const uint8_t*, size_t, JpegReadMode, JPEGData*, Ranges*);
}

namespace {
using namespace brunsli;
using Geometry = std::vector<std::pair<U,U>>;

// All rows in one component share the same plane. When a sampling
// factor crosses scanlines, defer only the lower rows in the current
// MCU strip. Neither omitted coefficients nor skipped blocks are stored.
struct InputBlocks {
  const Plane& suffix;
  size_t bytes;
  struct Component {
    std::vector<FrequencyWriter> rows;
    void flush() {
      for (size_t j=1;j<rows.size();++j) {
        for (unsigned band=0;band<FrequencyMap::bands;++band) {
          auto& src=rows[j].columns[band]->entries;
          auto& dst=rows[0].columns[band]->entries;
          if (src.compact() && dst.compact()) {
            auto& items=src.narrow();
            dst.narrow().insert(dst.narrow().end(),items.begin(),items.end());
            items.clear();
          } else {
            for (auto entry:src) dst.push_back(entry);
            src=List();
          }
        }
      }
    }
  };
  std::vector<Component> parts;
  static void put(void* context,int c,int block,int row,int pitch,const coeff_t* v,U support) {
    auto& input=*static_cast<InputBlocks*>(context);
    if (unsigned(c)>=input.parts.size()) input.parts.resize(c+1);
    auto& dst=input.parts[c];
    while (dst.rows.size()<=unsigned(row)) {
      auto& line=dst.rows.emplace_back(input.suffix);
      // A reserve hint for the primary stream only. Its sum depends
      // on coded bytes, never on the declared grid or empty extent.
      if (dst.rows.size()==1) {
        for (unsigned j=0;j<FrequencyMap::bands;++j)
          line.columns[j]->entries.reserve(input.bytes*(line.width[j]+4)/160);
      }
    }
    if (!row && dst.rows.size()>1 && !(block%pitch)) dst.flush();
    if (support) dst.rows[row].put(block,support,[&](unsigned x){return v[x];});
  }
  Sections finish(size_t c) {
    if (c>=parts.size() || parts[c].rows.empty()) return FrequencyWriter(suffix).columns;
    parts[c].flush();
    return std::move(parts[c].rows[0].columns);
  }
};

struct OutputBlocks {
  struct Component {
    std::vector<FrequencyReader> rows;
    size_t used=0;
  };
  U zigzag[64];
  std::vector<Component> parts;
  OutputBlocks() {
    for (unsigned j=0;j<64;++j) zigzag[kJPEGNaturalOrder[j]]=U(1)<<j;
  }
  void begin(const Plane& suffix,const Sections& columns,unsigned height) {
    auto& dst=parts.emplace_back();
    for (unsigned j=0;j<height;++j) dst.rows.emplace_back(suffix,columns);
  }
  static U get(void* context,int c,int block,int row,int pitch,coeff_t* data) {
    auto& output=*static_cast<OutputBlocks*>(context);
    auto& src=output.parts[c];
    auto& cursor=src.rows[row];
    if (src.rows.size()>1 && !(block%pitch)) cursor.advance(block);
    U support=0;
    cursor.block(block,[&](unsigned x,I v) {
      data[x]=coeff_t(v);
      support|=output.zigzag[x];
    });
    src.used+=std::popcount(support);
    return support;
  }
  void finish() const {
    for (const auto& component:parts)
      if (component.used!=component.rows[0].count)
        throw invalid_argument("coefficient outside JPEG scan");
  }
};

JPEGData parse(std::string_view bytes, JpegReadMode mode, Ranges* ranges,InputBlocks* input=nullptr) {
  JPEGData jpg;
  jpg.put_block=InputBlocks::put;
  jpg.block_host=input;
  if (!ReadFields(reinterpret_cast<const uint8_t*>(bytes.data()), bytes.size(),
                  mode, &jpg, ranges)) {
    throw invalid_argument("Brunsli JPEG read error " +
                           std::to_string(static_cast<int>(jpg.error)));
  }
  return jpg;
}

Geometry geometry(const JPEGData& jpg) {
  Geometry blocks;
  for (const auto& c : jpg.components)
    blocks.emplace_back(c.height_in_blocks,c.width_in_blocks);
  return blocks;
}

Bytes octets(const std::vector<uint8_t>& v) { return {v.begin(),v.end()}; }

void put(Bytes& field, unsigned n) {
  for (int i = 0; i < 4; ++i) field.push_back(char(n>>(8*i)));
}

unsigned get(const Bytes& field, size_t pos) {
  unsigned n = 0;
  for (int i = 0; i < 4; ++i) n |= unsigned(uint8_t(field.at(pos+i)))<<(8*i);
  return n;
}

struct Image {
  Bytes order;
  Headers fields;
  std::vector<Sections> rows;
};

Image unpack(std::string_view data,const Plane& suffix,Geometry* layout=nullptr) {
  Ranges markers;
  InputBlocks input{suffix,data.size(),{}};
  const JPEGData jpg = parse(data,JPEG_READ_ALL,&markers,&input);
  if (layout) *layout=geometry(jpg);
  Image img{octets(jpg.marker_order),{},{}};
  size_t m = 0, extra = 0;
  for (const uint8_t tag : jpg.marker_order) {
    if (tag == 0xff) {
      img.fields.push_back(octets(jpg.inter_marker_data.at(extra++)));
    } else {
      const auto [start,end] = markers.at(m++);
      if (tag == 0xd9) {
        img.fields.push_back(octets(jpg.tail_data));
      } else {
        const size_t skip = start == end ? 0 : 2;
        img.fields.emplace_back(data.substr(start+skip,end-start-skip));
      }
    }
  }
  Bytes padding;
  if (jpg.has_zero_padding_bit) {
    for (int bit : jpg.padding_bits) padding.push_back(char(1-bit));
  }
  img.fields.push_back(std::move(padding));
  for (const auto& scan : jpg.scan_info) {
    Bytes reset, runs;
    for (int i : scan.reset_points) put(reset,i);
    for (const auto& run : scan.extra_zero_runs) {
      put(runs,run.block_idx);
      put(runs,run.num_extra_zero_runs);
    }
    img.fields.push_back(std::move(reset));
    img.fields.push_back(std::move(runs));
  }
  for (const auto& c : jpg.components) {
    if (jpg.direct_blocks) {
      img.rows.push_back(input.finish(img.rows.size()));
      continue;
    }
    // Progressive refinements modify previously received coefficients.
    FrequencyWriter dst(suffix);
    std::array<size_t,FrequencyMap::bands> counts{};
    for (size_t base=0;base<c.coeffs.size();base+=64) {
      U bits=block_support(c.coeffs.data()+base);
      for (unsigned j=0;j<counts.size();++j)
        counts[j]+=std::popcount(bits&dst.mask[j]);
    }
    for (unsigned j=0;j<counts.size();++j) dst.columns[j]->entries.reserve(counts[j]);
    for (size_t base=0;base<c.coeffs.size();base+=64) {
      const auto* values=c.coeffs.data()+base;
      dst.put(base/64,block_support(values),[&](unsigned i){return values[i];});
    }
    img.rows.push_back(std::move(dst.columns));
  }
  return img;
}

Bytes markers(const Bytes& order, const Headers& fields) {
  Bytes result("\xff\xd8");
  for (size_t i = 0; i < order.size(); ++i) {
    const uint8_t tag = order[i];
    const auto& body = fields.at(i);
    if (tag != 0xff) {
      result.push_back(char(0xff));
      result.push_back(char(tag));
      if (tag < 0xd0 || tag > 0xd9) {
        const size_t len = body.size()+2;
        if (len > 65535) throw invalid_argument("JPEG segment length");
        result.push_back(char(len >> 8));
        result.push_back(char(len));
      }
    }
    result += body;
  }
  return result;
}

size_t collect(void* ptr, const uint8_t* data, size_t size) {
  static_cast<Bytes*>(ptr)->append(reinterpret_cast<const char*>(data),size);
  return size;
}

Bytes pack(const Bytes& order, const Headers& fields, const std::vector<Sections>& coefficients,const Plane& suffix) {
  // A fresh marker stream with no entropy scans or original_jpg.
  JPEGData jpg = parse(markers(order,fields),JPEG_READ_ALL,nullptr);
  size_t k = order.size();
  const auto& padding = fields.at(k++);
  jpg.has_zero_padding_bit = !padding.empty();
  for (char d : padding) jpg.padding_bits.push_back(1-d);
  for (auto& scan : jpg.scan_info) {
    const auto& reset = fields.at(k++);
    const auto& runs = fields.at(k++);
    for (size_t i = 0; i < reset.size(); i += 4) scan.reset_points.push_back(get(reset,i));
    for (size_t i = 0; i < runs.size(); i += 8)
      scan.extra_zero_runs.push_back({int(get(runs,i)),int(get(runs,i+4))});
  }
  if (coefficients.size() != jpg.components.size() || k != fields.size())
    throw invalid_argument("JPEG fields contradict the frame header");
  OutputBlocks output;
  jpg.get_block=OutputBlocks::get;
  jpg.block_host=&output;
  for (size_t c = 0; c < coefficients.size(); ++c) {
    if (jpg.direct_blocks) {
      output.begin(suffix,coefficients[c],jpg.components[c].v_samp_factor);
      continue;
    }
    auto& lane = jpg.components[c].coeffs;
    FrequencyReader src(suffix,coefficients[c]);
    src.each(lane.size()/64,[&](U block,unsigned x,I v){lane[block*64+x]=coeff_t(v);});
  }
  Bytes out;
  size_t occupied=0;
  for (auto& c:output.parts) occupied+=c.rows[0].count;
  out.reserve(occupied);
  if (!WriteJpeg(jpg,JPEGOutput(collect,&out)))
    throw invalid_argument("unrepresentable JPEG description");
  output.finish();
  return out;
}
}  // namespace

#ifdef CCC_NATIVE
Parsed enclosure::jpeg_publication(View bytes) {
    Geometry layout;
    auto img=unpack(bytes,frequency_plane(),&layout);
    std::vector<Product> roots;
    for (auto [y,x]:layout) {
        Axes axes{Axis::fixed("block_y",y),Axis::fixed("block_x",x)};
        for (auto f:frequencies()) axes.push_back(f);
        roots.push_back({"DCT",std::move(axes),1,{"real"},32767,32768,0,roots.size()});
    }
    Parsed doc("jpeg",{img.order},std::move(roots),std::move(img.fields));
    for (size_t j=0;j<img.rows.size();++j) doc.assign(j,std::move(img.rows[j]));
    return doc;
}
Bytes enclosure::jpeg_source(const Parsed& doc) {
    Headers fields;
    for (U i=4+doc.layout_size;i<doc.fields.size();++i) fields.push_back(doc.field(i));
    std::vector<Sections> components;
    for (U i=0;i<doc.chart.roots.size();++i) components.push_back(doc.columns(i));
    return pack(doc.layout(0),fields,components,frequency_plane());
}
#else
PYBIND11_MODULE(_enclosure_jpeg, m) {
  // Register the core's shared Relation holder before returning any rows.
  py::module_::import("_enclosure");
  m.def("jpeg_fields",[](py::buffer data,const Plane& suffix){
    auto b=data.request();
    if (b.ndim!=1 || b.itemsize!=1 || b.strides[0]!=1)
      throw invalid_argument("expected a contiguous JPEG buffer");
    Image img;
    { py::gil_scoped_release unlock;
      img = unpack({static_cast<const char*>(b.ptr),size_t(b.size)},suffix); }
    py::list fields;
    for (const auto& body : img.fields) fields.append(py::bytes(body));
    return py::make_tuple(py::bytes(img.order),fields,img.rows);
  });
  m.def("jpeg_geometry",[](const Bytes& order, const Headers& fields){
    const auto jpg = parse(markers(order,fields),JPEG_READ_HEADER,nullptr);
    return std::make_tuple(jpg.height,jpg.width,geometry(jpg));
  },py::call_guard<py::gil_scoped_release>());
  m.def("jpeg_pack",[](const Bytes& order, const Headers& fields, const std::vector<Sections>& rows,const Plane& suffix){
    Bytes data;
    { py::gil_scoped_release unlock; data = pack(order,fields,rows,suffix); }
    return py::bytes(data);
  });
}

#endif
