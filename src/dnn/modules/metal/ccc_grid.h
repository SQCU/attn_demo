#pragma once
#include "ccc_config.h"
#include "tensor_mesh.h"
#include <mlx/mlx.h>

namespace training {
using Array=mx::array;
using Arrays=std::vector<Array>;
using Fn=std::function<Arrays(const Arrays&)>;
inline Array fp(const Array& a) {return mx::astype(a,mx::float32);}
inline Array bf(const Array& a) {return mx::astype(a,mx::bfloat16);}
inline Array reduce(const Array& x,const ds::Group& group) {
    return ds::all_sum(mx::contiguous(fp(x)),group);
}
inline Array feature_sum(const Array& x,const ds::Group& group,bool cycle) {
    return cycle ? ds::all_sum(mx::contiguous(bf(x)),group) : bf(reduce(x,group));
}
struct Grid {
    static int find(const Rows& rows,int rank) {
        for (size_t i=0;i<rows.size();++i)
            if (std::find(rows[i].begin(),rows[i].end(),rank)!=rows[i].end()) return int(i);
        throw std::invalid_argument("rank missing in the configured grid");
    }
    static Rows transpose(const Rows& rows) {
        Rows columns(rows.at(0).size());
        for (auto& row:rows) for (size_t j=0;j<columns.size();++j) columns[j].push_back(row.at(j));
        return columns;
    }
    const int rank,row;
    const Cabling links;
    const ds::Group all,features,replicas;
    const bool cycle;
    const Fn fanout;
    Grid(const Config& cfg,const std::string& file,int member)
        :rank(member),row(find(cfg.grid,rank)),links(file,rank),
         all(links.collective(cfg.port)),
         features(Cabling(file,rank,cfg.grid[row]).collective(cfg.port+1)),
         replicas(links.collective(cfg.port+2,transpose(cfg.grid))),
         cycle(cfg.cycle),
         fanout(mx::custom_vjp([](const Arrays& x){return x;},
             [group=features,pair=cycle](const Arrays&,const Arrays& dx,const Arrays&) {
                 return Arrays{feature_sum(dx[0],group,pair)};
             })) {
        if (cycle) transport(features).prepare_cycle(Cabling(file,rank,cfg.grid[row]).peers);
    }
    int rows() const {return replicas.size();}
    int shards() const {return features.size();}
    int column() const {return features.rank();}
    Array split(const Array& x) const {return fanout({x})[0];}
    Array combine(const Array& x) const {return feature_sum(x,features,cycle);}
    // Used solely for the instrumented phase run.
    void align() const {mx::eval(reduce(Array(1.f),all));}
};
} // namespace training
