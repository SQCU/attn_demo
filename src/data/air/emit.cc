// Direct binary AIR 2.8. This build tool links against the Mesh archive
// encoder. No shader frontend, textual assembly, or runtime compilation.
#include "arrays.h"
#include "dictionary.h"
#include "field.h"
#include "engram.h"
#include "product.h"
#include "section.h"

int main() {
    using namespace cca::air;
    constexpr Module program[]={
        {"field_presence",Section::presence},
        {"field_pack",Section::pack},
        {"field_unpack",Section::unpack},
        {"path_compose",Paths::compose},
        {"path_ordinal",Paths::ordinal},
        {"scope_presence",scope_presence},
        {"engram_keys",engram_keys},
        {"transfer",transfer},
        {"window_targets",targets},
        {"plane_inventory",planes<false>},
        {"plane_scatter",planes<true>},
        {"indexed_runs",indexed_runs},
        {"transpose_incidence",incidence},
        {"display_intervals",display},
        {"square_support",support},
        {"undo_q32",recover},
        {"sparse_q32",project<false>},
        {"wide_q32",project<true>},
        {"periodic_q32",periodic},
        {"plane_gather",lift<Band::Input>},
        {"spatial_lift",lift<Band::Temporal>},
        {"isolated_lift",lift<Band::Isolated>},
        {"dictionary_relation",dictionary<&Dictionary::relation>},
        {"dictionary_select",dictionary<&Dictionary::select>},
        {"width_gather",width_gather},
        {"width_scatter",width_scatter},
        {"dictionary_measure",dictionary<&Dictionary::expand<true>>},
        {"dictionary_rank",dictionary<&Dictionary::rank>},
        {"dictionary_expand",dictionary<&Dictionary::expand<false>>},
    };
    constexpr mesh_air_abi_t abi={{2,8},{4,0},{26,0},0x8001,{2,9},0x8100};
    constexpr size_t count=std::size(program);
    std::array<mesh_air_kernel_blob_t,count> blobs;
    std::array<std::vector<uint8_t>,count> code;
    std::vector<uint8_t> scratch(1024*1024);
    for(size_t i=0;i<count;++i) {
        auto [name,emit]=program[i];
        Region r;
        if(!fn_bind_workspace(&r.f,scratch.data(),scratch.size(),0)) return 1;
        emit(r);
        fn_ret(&r.f);
        auto& bytes=code[i];
        bytes.resize(scratch.size());
        size_t size=0;
        int status=serialize_air_module(&r.f,name,bytes.data(),bytes.size(),&size);
        if(status) {
            std::fprintf(stderr,"AIR %s status %d\n",name,status);
            return 1;
        }
        blobs[i]={name,bytes.data(),size};
    }
    size_t length=0;
    if(mesh_air_emit_mtlb_archive(&abi,blobs.data(),count,nullptr,0,&length)) return 1;
    std::vector<uint8_t> library(length);
    if(mesh_air_emit_mtlb_archive(&abi,blobs.data(),count,library.data(),library.size(),&length)) return 1;
    std::puts("alignas(16) static constexpr unsigned char ccctok_air[]={");
    for(size_t i=0;i<length;++i)
        std::printf("0x%02x,%c",library[i],i%16==15?'\n':' ');
    std::puts("\n};");
    return std::ferror(stdout)!=0;
}
