#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>
#include "tensor_mesh.h"
namespace nb = nanobind;

NB_MODULE(_tensor_group, m) {
    m.def("open", [](const std::string& path,int port,int rank,const std::vector<int>& nodes,
                     const Rows& teams) {
        Cabling links(path,rank,nodes);
        ds::Group group=[&] {
            nb::gil_scoped_release unlock;
            return links.collective(port,teams);
        }();
        return nb::make_tuple(group,links.rank,links.size(),links.peers);
    });
    m.def("counters", [](const ds::Group& group) {
        return transport(group).metrics();
    });
    m.def("distribute", [](const ds::Group& group, nb::bytes data, size_t width) {
        auto* native=&transport(group);
        const char* src=data.c_str();
        size_t size=data.size();
        std::vector<float> buffer;
        {
            nb::gil_scoped_release unlock;
            buffer=native->distribute(src,size,width);
        }
        return nb::bytes(buffer.data(),buffer.size()*sizeof(float));
    });
}
