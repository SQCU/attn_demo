// SPDX-License-Identifier: LGPL-2.1-or-later
// Reversible traversal of FFmpeg's MPEG audio Layer II syntax tables.
// The only bit spans left opaque are headers, CRC and ancillary data.
// A shared stereo word has one coded address, even for two output channels.
#pragma once

namespace {
bool layer2_header(MPADecodeHeader& h,unsigned header) {
    return ff_mpa_check_header(header)>=0 &&
           avpriv_mpegaudio_decode_header(&h,header)==0 && h.layer==2;
}

struct Layer2 {
    View input;
    Bits output;
    U pos=0,frames=0;
    std::array<Collector,4> values;
    std::array<U,4> cursor{};
    const Sections& rows;
    const bool inverse;

    Layer2(View s,const Sections& r,bool writing):input(s),rows(r),inverse(writing) {}

    U position() const {return inverse ? output.used : pos;}

    unsigned read(unsigned k) {
        if (k>input.size()*8-pos) throw invalid_argument("incomplete MP2 field");
        unsigned word=0;
        while (k) {
            unsigned take=std::min<unsigned>(8-(pos&7),k);
            auto byte=uint8_t(input[pos/8]);
            word=(word<<take)|((byte>>(8-(pos&7)-take))&((1u<<take)-1));
            pos+=take;
            k-=take;
        }
        return word;
    }

    int scalar(unsigned field,U site,int v,int lo,int hi) {
        if (!inverse) {
            if (v) values[field].entries.push_back({site,v});
        } else {
            const auto& r=rows[field]->entries;
            U& p=cursor[field];
            if (p==r.size() || r[p].site!=site) return 0;
            I x=r[p++].value;
            if (x<lo || x>hi) throw invalid_argument("MP2 operand outside coding table");
            v=int(x);
        }
        return v;
    }

    int fixed(unsigned field,U site,int width) {
        auto v=scalar(field,site,inverse ? 0 : read(width),0,(1<<width)-1);
        if (inverse) output.put(width,v);
        return v;
    }

    void triple(U site,int q) {
        int bits=ff_mpa_quant_bits[q],steps=ff_mpa_quant_steps[q],center=steps/2;
        // A grouped word is three base-steps digits, low digit first.
        unsigned packed=bits<0 && !inverse ? read(-bits) : 0;
        unsigned weight=1;
        for (int m=0;m<3;++m) {
            int code=0;
            if (!inverse) {
                if (bits>0) code=read(bits);
                else {code=packed%steps; packed/=steps;}
            }
            int hi=bits<0 ? steps-1 : (1<<bits)-1;
            code=scalar(3,site+m,code-center,-center,hi-center)+center;
            if (inverse) {
                if (bits>0) output.put(bits,code);
                else {packed+=code*weight; weight*=steps;}
            }
        }
        if (bits<0) {
            if (inverse) output.put(-bits,packed);
            else if (packed) throw invalid_argument("reserved MP2 group code");
        }
    }

    void frame(U size) {
        U start=position();
        MPADecodeHeader h{};
        unsigned header=read(32);
        if (!layer2_header(h,header) || h.frame_size<4 || U(h.frame_size)>size-start/8)
            throw invalid_argument("expected complete Layer II frames");
        U end=start+U(h.frame_size)*8;
        output.put(32,header);
        if (h.error_protection) output.put(16,read(16));
        int table=ff_mpa_l2_select_table(h.bit_rate/1000,h.nb_channels,h.sample_rate,h.lsf);
        const auto* alloc=ff_mpa_alloc_tables[table];
        int bands=ff_mpa_sblimit_table[table];
        int split=h.mode==1 ? std::min(bands,4*(h.mode_ext+1)) : bands;
        int quant[64]{},reuse[64]{};
        U base=frames*64;
        for (int i=0;i<bands;++i) {
            int bits=alloc[0];
            for (int c=0;c<(i<split ? h.nb_channels : 1);++c) {
                int k=2*i+c;
                int code=fixed(0,base+k,bits);
                if (code) quant[k]=alloc[code]+1;
            }
            if (i>=split) quant[2*i+1]=quant[2*i];
            alloc+=1<<bits;
        }
        for (int k=0;k<bands*2;++k)
            if (quant[k]) reuse[k]=fixed(1,base+k,2);
        for (int k=0;k<bands*2;++k) if (quant[k]) {
            U a=(base+k)*3;
            fixed(2,a,6);
            if (reuse[k]==0 || reuse[k]==3) fixed(2,a+1,6);
            if (reuse[k]==0 || reuse[k]==1) fixed(2,a+2,6);
        }
        for (int group=0;group<12;++group)
            for (int i=0;i<bands;++i)
                for (int c=0;c<(i<split ? h.nb_channels : 1);++c) {
                    int k=2*i+c;
                    if (quant[k]) triple(((frames*12+group)*64+k)*3,quant[k]-1);
                }
        if (position()>end) throw invalid_argument("MP2 frame overrun");
        U tail=end-position();
        output.copy(input,pos,pos+tail);
        pos+=tail;
        ++frames;
    }

    void transfer(U size) {
        if (inverse && rows.size()!=4) throw invalid_argument("MP2 row count");
        if (size>UINT64_MAX/8) throw invalid_argument("MP2 byte length");
        while (position()<8*size) frame(size);
        output.finish();
        if (inverse) for (size_t j=0;j<4;++j)
            if (cursor[j]!=rows[j]->entries.size()) throw invalid_argument("unused MP2 operands");
    }
};

#ifndef CCC_NATIVE
void bind_layer2(py::module_& m) {
    m.def("layer2_fields",[](const Bytes& data)->py::object {
        const Sections empty;
        Layer2 reader(data,empty,false);
        MPADecodeHeader h{};
        if (data.size()<4 || !layer2_header(h,reader.read(32))) return py::none();
        reader.pos=0;
        Sections rows;
        {
            py::gil_scoped_release unlock;
            reader.transfer(data.size());
            for (auto& field:reader.values) rows.emplace_back(field.finish());
        }
        return py::make_tuple(reader.frames,reader.output.used,py::bytes(reader.output.data),rows);
    });
    m.def("layer2_restore",[](U size,U frames,U bits,const Bytes& data,const Sections& rows) {
        if (bits/8+bool(bits%8)!=data.size()) throw invalid_argument("MP2 syntax length");
        Layer2 writer(data,rows,true);
        {py::gil_scoped_release unlock;writer.transfer(size);}
        if (writer.frames!=frames || writer.pos!=bits)
            throw invalid_argument("MP2 syntax tail or inconsistent frame count");
        return py::bytes(writer.output.data);
    });
}
#endif
} // namespace
