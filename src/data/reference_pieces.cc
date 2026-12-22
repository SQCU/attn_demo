#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#ifdef CCC_MESH
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <time.h>
#include "mesh-as4-ane.h"
#include "mesh-matrix-codec.h"
#endif
#define CCC_LAND
#include "piece_engine.h"

namespace py = pybind11;
namespace {
#include "piece_buffers.h"
#include "piece_batches.h"
#ifdef CCC_MESH
#include "piece_mesh.h"
#endif

struct Census {
    vector<Count> counts;
    std::mutex lock;
    const Pieces& model;
    explicit Census(const Pieces& p): counts(p.size()), model(p) {}
    void observe(Bytes s,bool cost) {
        std::lock_guard guard(lock);
        if (cost) model.increases(s,counts);
        else for (auto k : model.encode(s)) ++counts[k];
    }
};

Bytes bytes(py::bytes b) {
    return {PyBytes_AS_STRING(b.ptr()),size_t(PyBytes_GET_SIZE(b.ptr()))};
}
} // namespace

PYBIND11_MODULE(_reference_pieces,m) {
    py::class_<Actions>(m,"Actions")
        .def_property_readonly("remaining",[](const Actions& a){return a.remaining;})
        .def_property_readonly("complete",[](const Actions& a){return !a.remaining;})
        .def_property_readonly("plans",[](const Actions& a){return a.compiled;})
        .def_property_readonly("periods",[](const Actions& a){return a.field.difficult.size();})
        .def("allows",&Actions::allows)
        .def("bits",[](Actions& a){
            const auto& row=a.row();
            return py::bytes(reinterpret_cast<const char*>(row.bits.data()),(a.field.pieces.size()+7)/8);
        })
        .def("take",[](Actions& a,Id k){a.take(k);})
        .def("read",[](Actions& a,py::buffer ids){
            auto buffer=ids.request();
            with_words(buffer,[&]<class Word>() {
                auto data=id_view<Word>(buffer);
                py::gil_scoped_release unlock;
                a.read<Word>(data,nullptr);
            });
        })
        .def("profile",[](Actions& a,py::buffer ids,bool full,bool overlap) -> py::tuple {
            auto buffer=ids.request();
            U forced=0,alternatives=0,peak=0;
            U compared=0,omitted=0,extra=0;
            double bits=0;
            std::unordered_set<const LiveRow*> seen;
            auto visit=[&](Id,const LiveRow& row){
                forced+=row.count==1;
                alternatives+=row.count;
                peak=std::max<U>(peak,row.count);
                bits+=std::log2(double(row.count));
                if (!overlap) return;
                // On the interior plateau every occurrence has the same
                // predicates. Keep all boundary and periodic observations.
                if (a.remaining>a.field.pieces.limit() && a.field.difficult.empty()
                    && !seen.emplace(&row).second) return;
                ++compared;
                for (Id k=0;k<a.field.pieces.size();++k) {
                    bool member=a.allows(k);
                    omitted+=member && !row.has(k);
                    extra+=!member && row.has(k);
                }
            };
            size_t n=with_words(buffer,[&]<class Word>() {
                auto data=id_view<Word>(buffer);
                py::gil_scoped_release unlock;
                return full ? a.read<Word>(data,visit,true) : a.read<Word>(data,nullptr,true);
            });
            if (overlap) return py::make_tuple(n,forced,alternatives,peak,bits,compared,omitted,extra);
            return py::make_tuple(n,forced,alternatives,peak,bits);
        },py::arg("ids"),py::arg("full")=true,py::arg("overlap")=false);
    m.def("literals",[](py::bytes x,bool compact){
        auto s=bytes(x);
        auto write=[&]<class Word>(){
            auto ids=allocate_result(s.size()*sizeof(Word));
            char* dest=PyBytes_AS_STRING(ids.ptr());
            if (s.size()<16384) widen<Word>(dest,s);
            else { py::gil_scoped_release release; widen<Word>(dest,s); }
            return ids;
        };
        return compact ? write.operator()<uint16_t>() : write.operator()<Id>();
    },py::arg("value"),py::arg("compact")=false);
    // For existing uint32 consumers and historical tape hashes only.
    // No widening is needed by either the host inverse or the verifier.
    m.def("ids32",[](py::buffer ids){
        auto buf=ids.request();
        if (!short_ids(buf)) throw invalid_argument("expected uint16 IDs");
        auto src=id_view<uint16_t>(buf);
        auto out=allocate_result(2*src.size());
        char* dst=PyBytes_AS_STRING(out.ptr());
        py::gil_scoped_release release;
        for (size_t i=0;i<src.size();i+=2) store_id<Id>(dst+2*i,read_id<uint16_t>(src.data()+i));
        return out;
    });
    m.def("mark",[](py::bytes x,bool caps){
        auto s=bytes(x);
        std::string out;
        { py::gil_scoped_release release; out=land::mark(s,caps); }
        return py::bytes(out);
    });
    m.def("unmark",[](py::bytes x) {
        auto s=bytes(x);
        land::Unmarker reader(Bytes::npos);
        { py::gil_scoped_release release; reader.read(s,0); }
        return py::bytes(reader.out);
    });
    py::class_<land::Unmarker>(m,"Unmarker")
        .def(py::init<size_t>())
        .def("read",[](land::Unmarker& reader,py::bytes x,size_t pos) {
            auto s=bytes(x);
            size_t at;
            { py::gil_scoped_release release; at=reader.read(s,pos); }
            if (!reader.done) return py::make_tuple(at,py::object(py::none()));
            return py::make_tuple(at,py::object(py::bytes(reader.out)));
        });
    py::class_<Replay>(m,"Replay").def_readonly("wire",&Replay::wire);
    auto engine=py::class_<Pieces>(m,"Pieces");
#ifdef CCC_MESH
    mesh_bind(m,engine);
#endif
    engine
        .def(py::init<vector<std::string>,vector<double>,bool>())
        .def("compile_last",[](const Pieces& p){
            py::gil_scoped_release unlock;
            const auto& a=p.frontier();
            return std::make_pair(a.table.size(),a.uncached);
        })
        .def("compile_check",[](const Pieces& p){
            py::gil_scoped_release unlock;
            const auto& q=p.actions().verifier();
            return std::make_tuple(q.group.size(),q.count,q.rounds,q.links.size()*sizeof(CheckRows::State));
        })
        .def("check_agreement",[](const Pieces& p){
            py::gil_scoped_release unlock;
            return p.actions().verifier().agreement(p);
        })
        .def("actions",[](const Pieces& p,U n,uint8_t lo,uint8_t hi) {
            if (lo>hi) throw invalid_argument("empty byte alphabet");
            return std::make_unique<Actions>(p,n,Interval{lo,hi},true);
        },py::keep_alive<0,1>())
        .def("field",[](const Pieces& p,Session& r){
            return std::make_unique<Actions>(p,r);
        },py::keep_alive<0,1>(),py::keep_alive<0,2>())
        .def("encode",[](const Pieces& p,py::bytes x,bool digit_ties,bool compact) {
            auto s=bytes(x);
            vector<Id> ids;
            { py::gil_scoped_release unlock; ids=p.encode(s,digit_ties); }
            if (!compact) return py::bytes(reinterpret_cast<const char*>(ids.data()),ids.size()*sizeof(Id));
            require_width<uint16_t>(p);
            auto out=allocate_result(ids.size()*sizeof(uint16_t));
            char* dst=PyBytes_AS_STRING(out.ptr());
            py::gil_scoped_release unlock;
            copy_words<uint16_t>(dst,ids);
            return out;
        },py::arg("value"),py::arg("digit_ties")=false,py::arg("compact")=false)
        .def("decode",&expand_tape,py::arg("ids"),py::arg("workers")=0,py::arg("indexed")=false)
        .def("pack",&pack_tape<Id>)
        .def("pack16",&pack_tape<uint16_t>)
        .def("verify",&verify_tape);
    py::class_<Census>(m,"Census")
        .def(py::init<const Pieces&>(),py::keep_alive<1,2>())
        .def_property_readonly("counts",[](Census& c){
            std::lock_guard guard(c.lock);
            return c.counts;
        })
        .def("observe",[](Census& c,py::bytes x,bool cost) {
            auto s=bytes(x);
            py::gil_scoped_release unlock;
            c.observe(s,cost);
        });
}
