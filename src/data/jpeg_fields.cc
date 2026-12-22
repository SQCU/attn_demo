// Only the JPEG reader and writer in Google Brunsli are used. The patch
// exposes marker payload ranges and accepts headers without entropy.
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <brunsli/jpeg_data_reader.h>
#include <brunsli/jpeg_data_writer.h>
#include "enclosure_frequency.h"
#include "enclosure_block.h"

namespace py = pybind11;
using namespace enclosure;
using Ranges = std::vector<std::pair<size_t,size_t>>;

namespace brunsli {
bool ReadFields(const uint8_t*, size_t, JpegReadMode, JPEGData*, Ranges*);
}

namespace {
using namespace brunsli;
using Geometry = std::vector<std::pair<U,U>>;

JPEGData parse(std::string_view bytes, JpegReadMode mode, Ranges* ranges) {
  JPEGData jpg;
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

Image unpack(std::string_view data,const Plane& suffix) {
  Ranges markers;
  const JPEGData jpg = parse(data,JPEG_READ_ALL,&markers);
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
  // Fresh JPEGData with zero coefficient arrays and no original_jpg.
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
  for (size_t c = 0; c < coefficients.size(); ++c) {
    auto& lane = jpg.components[c].coeffs;
    FrequencyReader src(suffix,coefficients[c]);
    src.each(lane.size()/64,[&](U block,unsigned x,I v){lane[block*64+x]=coeff_t(v);});
  }
  Bytes out;
  if (!WriteJpeg(jpg,JPEGOutput(collect,&out)))
    throw invalid_argument("unrepresentable JPEG description");
  return out;
}
}  // namespace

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
