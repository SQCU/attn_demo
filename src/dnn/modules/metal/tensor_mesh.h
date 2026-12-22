#pragma once
#include "tensor_group.h"
#include <mlx/distributed/ops.h>
#include <map>
#include <numeric>
#include <fstream>
#include <queue>
#include <set>

namespace {
// The same numbered vertices and link-local addresses serve MLX sums and
// independent window transfers. The different queues use distinct ports.
struct Cabling {
    using Endpoint=std::pair<std::string,std::string>;
    std::vector<std::map<int,Endpoint>> edge;
    int rank;
    std::vector<int> peers;
    std::vector<std::string> local,remote;

    Cabling(const std::string& file,int member,const std::vector<int>& subset={}) {
        std::ifstream input(file);
        std::map<int,std::map<int,Endpoint>> raw;
        int u,v;
        std::string a,b;
        while (input>>u>>v>>a>>b) raw[u][v]={a,b};
        if (raw.empty()) throw std::invalid_argument("missing direct links "+file);
        auto nodes=subset;
        if (nodes.empty()) for (auto& [n,_]:raw) nodes.push_back(n);
        auto index=[&](int n) {return int(std::find(nodes.begin(),nodes.end(),n)-nodes.begin());};
        rank=index(member);
        edge.resize(nodes.size());
        for (int i=0;i<size();++i)
            for (auto& [n,ep]:raw.at(nodes[i])) if (index(n)<size()) edge[i][index(n)]=ep;
        for (auto& [n,ep]:edge.at(rank)) {
            peers.push_back(n);
            local.push_back(ep.first);
            remote.push_back(ep.second);
        }
    }
    int size() const {return int(edge.size());}
    int link(int n) const {return int(std::find(peers.begin(),peers.end(),n)-peers.begin());}

    using Use=std::map<std::tuple<int,int,int>,int>;
    // One shortest-path tree per interval. Minimize the current maximum
    // depth-local cable load at equal distance. Omit unneeded leaves.
    Rows tree(int root,const std::vector<int>& team,Use& use) const {
        std::vector<int> depth(size(),-1);
        std::queue<int> frontier;
        depth[root]=0;
        frontier.push(root);
        while (!frontier.empty()) {
            int u=frontier.front();
            frontier.pop();
            for (auto& [n,_]:edge[u]) if (depth[n]<0) {
                depth[n]=depth[u]+1;
                frontier.push(n);
            }
        }
        std::set<int> needed(team.begin(),team.end());
        for (int n:team) if (depth.at(n)<0) throw std::invalid_argument("disconnected tensor grid");
        Rows edges;
        for (int d=*std::max_element(depth.begin(),depth.end());d>0;--d) {
            for (int n=0;n<size();++n) if (depth[n]==d && needed.contains(n)) {
                auto cost=[&](int p) {return std::tuple{use[{d,n,p}],use[{0,n,p}],p};};
                int parent=-1;
                for (auto& [p,_]:edge[n]) if (depth[p]==d-1)
                    if (parent<0 || cost(p)<cost(parent)) parent=p;
                needed.insert(parent);
                ++use[{d,n,parent}];
                ++use[{0,n,parent}];
                edges.push_back({d,n,parent});
            }
        }
        return edges;
    }
    ds::Group collective(int port,Rows teams={}) const {
        if (teams.empty()) {
            teams.emplace_back(size());
            std::iota(teams[0].begin(),teams[0].end(),0);
        }
        Use use;
        int stages=0;
        Rows plan;
        auto has=[](const auto& row,int n){return std::find(row.begin(),row.end(),n)!=row.end();};
        std::vector<int> slots;
        for (int root=0;root<size();++root) {
            auto it=std::find_if(teams.begin(),teams.end(),[&](auto& t){return has(t,root);});
            if (it==teams.end()) throw std::invalid_argument("missing tensor group member");
            int slice=1+int(std::find(it->begin(),it->end(),root)-it->begin());
            slots.push_back(has(*it,rank)?slice:-slice);
            for (auto& e:tree(root,*it,use)) {
                stages=std::max(stages,e[0]);
                if (rank==e[1]) plan.push_back({e[0],link(e[2]),1,root});
                if (rank==e[2]) plan.push_back({e[0],link(e[1]),0,root});
            }
        }
        plan.push_back({stages,-1,0,0});
        return ds::Group(std::make_shared<TensorGroup>(rank,size(),port,peers,local,remote,plan,slots));
    }
};
TensorGroup& transport(const ds::Group& g) {
    return *static_cast<TensorGroup*>(g.raw_group().get());
}
} // namespace
