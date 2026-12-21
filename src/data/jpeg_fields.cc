// Adapter for the JPEG reader and writer in Google Brunsli. No Brunsli
// bitstream is created. jpeg_markers.patch exposes header ranges at parse
// time and parses those headers without entropy on the inverse path.
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <brunsli/jpeg_data_reader.h>
#include <brunsli/jpeg_data_writer.h>
#include <string>
#include <vector>

namespace py = pybind11;
using Ranges = std::vector<std::pair<size_t, size_t>>;

namespace brunsli {
bool ReadFields(const uint8_t*, size_t, JpegReadMode, JPEGData*, Ranges*);
}

namespace {
using namespace brunsli;
using ByteVector = std::vector<uint8_t>;

JPEGData parse(const std::string& bytes, JpegReadMode mode, Ranges* ranges) {
  JPEGData jpg;
  if (!ReadFields(reinterpret_cast<const uint8_t*>(bytes.data()), bytes.size(),
                  mode, &jpg, ranges)) {
    throw py::value_error("Brunsli JPEG read error " +
                          std::to_string(static_cast<int>(jpg.error)));
  }
  return jpg;
}

py::tuple geometry(const JPEGData& jpg) {
  py::list blocks;
  for (const auto& c : jpg.components) {
    blocks.append(py::make_tuple(c.height_in_blocks, c.width_in_blocks));
  }
  return py::make_tuple(jpg.height, jpg.width, py::tuple(blocks));
}

py::bytes bytes(const ByteVector& data) {
  return py::bytes(reinterpret_cast<const char*>(data.data()), data.size());
}

py::tuple unpack(const std::string& data) {
  Ranges markers;
  const JPEGData jpg = parse(data, JPEG_READ_ALL, &markers);
  py::list bodies, coefficients;
  size_t m = 0, extra = 0;
  for (const uint8_t marker : jpg.marker_order) {
    if (marker == 0xff) {
      bodies.append(bytes(jpg.inter_marker_data.at(extra++)));
    } else {
      const auto [start, end] = markers.at(m++);
      if (marker == 0xd9) {
        bodies.append(bytes(jpg.tail_data));
      } else {
        // No marker tag or redundant length in these fields.
        const size_t skip = start == end ? 0 : 2;
        bodies.append(py::bytes(data.substr(start + skip, end - start - skip)));
      }
    }
  }
  py::dict exceptions;
  for (size_t i = 0; i < jpg.scan_info.size(); ++i) {
    const auto& scan = jpg.scan_info[i];
    if (scan.reset_points.empty() && scan.extra_zero_runs.empty()) continue;
    py::list runs;
    for (const auto& run : scan.extra_zero_runs) {
      runs.append(py::make_tuple(run.block_idx, run.num_extra_zero_runs));
    }
    exceptions[py::int_(i)] = py::make_tuple(scan.reset_points, runs);
  }
  for (const auto& c : jpg.components) {
    py::dict entries;
    for (size_t i = 0; i < c.coeffs.size(); ++i) {
      if (c.coeffs[i]) entries[py::int_(i)] = py::int_(c.coeffs[i]);
    }
    coefficients.append(entries);
  }
  auto padding = jpg.has_zero_padding_bit ? jpg.padding_bits : std::vector<int>();
  return py::make_tuple(bytes(jpg.marker_order), bodies, padding, exceptions,
                        geometry(jpg), coefficients);
}

size_t collect(void* ptr, const uint8_t* data, size_t size) {
  static_cast<std::string*>(ptr)->append(reinterpret_cast<const char*>(data), size);
  return size;
}

py::bytes pack(const std::string& headers, const std::vector<int>& padding,
               const py::dict& exceptions, const py::list& coefficients) {
  // This starts with a fresh JPEGData, zero coefficient arrays, and no
  // original_jpg. Only the marker headers are present in the input.
  JPEGData jpg = parse(headers, JPEG_READ_ALL, nullptr);
  jpg.has_zero_padding_bit = !padding.empty();
  jpg.padding_bits = padding;
  for (const auto& [key, value] : exceptions) {
    auto& scan = jpg.scan_info.at(py::cast<size_t>(key));
    const py::tuple facts = py::cast<py::tuple>(value);
    scan.reset_points = py::cast<std::vector<int>>(facts[0]);
    for (const auto& pair : facts[1]) {
      const auto [where, count] = py::cast<std::pair<int,int>>(pair);
      scan.extra_zero_runs.push_back({where, count});
    }
  }
  if (coefficients.size() != jpg.components.size()) {
    throw py::value_error("JPEG component count differs from frame header");
  }
  for (size_t k = 0; k < jpg.components.size(); ++k) {
    auto& lane = jpg.components[k].coeffs;
    for (const auto& [key, value] : py::cast<py::dict>(coefficients[k])) {
      lane.at(py::cast<size_t>(key)) = py::cast<coeff_t>(value);
    }
  }
  std::string out;
  if (!WriteJpeg(jpg, JPEGOutput(collect, &out))) {
    throw py::value_error("Brunsli cannot represent this JPEG description");
  }
  return py::bytes(out);
}
}  // namespace

PYBIND11_MODULE(_enclosure_jpeg, m) {
  m.def("unpack", &unpack);
  m.def("geometry", [](const std::string& headers) {
    return geometry(parse(headers, brunsli::JPEG_READ_HEADER, nullptr));
  });
  m.def("pack", &pack);
}
