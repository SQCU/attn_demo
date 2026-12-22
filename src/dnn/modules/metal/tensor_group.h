// A tensor-parallel MLX distributed group for heterogeneous Thunderbolt fabrics.
// MLX's shipped TCP ring accepts IPv4 host:port. The active TB4 interfaces
// have scoped IPv6 addresses. Use all the direct edges of the observed graph.
// Each destination interval has ONE reduction tree, then the same tree in
// reverse. No workspaces sized by the training set or the number of updates.
#pragma once
#include "tensor_cycle.h"
#include <mlx/backend/cpu/encoder.h>
#include <mlx/distributed/distributed_impl.h>
#include <Accelerate/Accelerate.h>
#include <fcntl.h>
#include <netdb.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/uio.h>
#include <unistd.h>
#include <chrono>
#include <cstring>
#include <stdexcept>
#include <system_error>
#include <thread>

namespace mx = mlx::core;
namespace ds = mx::distributed;
using Clock = std::chrono::steady_clock;
using Rows = std::vector<std::vector<int>>;

namespace {
void check(int result, const char *op) {
    if (result < 0) throw std::system_error(errno, std::generic_category(), op);
}
struct Socket {
    int fd = -1;
    Socket() = default;
    Socket(const Socket&) = delete;
    ~Socket() { if(fd >= 0) close(fd); }
    void create() {
        if(fd >= 0) close(fd);
        fd = socket(AF_INET6, SOCK_STREAM, 0);
        check(fd,"tensor socket");
        option(SOL_SOCKET, SO_REUSEADDR, 1);
        option(SOL_SOCKET, SO_NOSIGPIPE, 1);
    }
    void option(int level, int name, int value) {
        check(setsockopt(fd,level,name,&value,sizeof(value)),"tensor socket options");
    }
    void configure() {
        option(SOL_SOCKET, SO_NOSIGPIPE, 1);
        option(IPPROTO_TCP, TCP_NODELAY, 1);
        check(fcntl(fd,F_SETFL,O_NONBLOCK),"async cable");
    }
};
sockaddr_in6 endpoint(const std::string& host, int port) {
    addrinfo hints{}, *addr = nullptr;
    hints.ai_family = AF_INET6;
    hints.ai_socktype = SOCK_STREAM;
    hints.ai_flags = AI_NUMERICHOST;
    auto err = getaddrinfo(host.c_str(), std::to_string(port).c_str(), &hints, &addr);
    if(err) throw std::runtime_error(host+": "+gai_strerror(err));
    auto out = *reinterpret_cast<const sockaddr_in6*>(addr->ai_addr);
    freeaddrinfo(addr);
    return out;
}
struct Transfer {
    std::vector<iovec> slices;
    size_t first = 0;
    bool active() const { return first < slices.size(); }
    template<class T> void add(T* p, size_t n) {
        if (n) slices.push_back({p,n*sizeof(T)});
    }
    void reset() { first=0; slices.clear(); }
    size_t advance(int fd, bool send) {
        auto *p = slices.data()+first;
        int k = int(slices.size()-first);
        ssize_t bytes = send ? writev(fd,p,k) : readv(fd,p,k);
        if(bytes<0 && (errno==EAGAIN || errno==EINTR)) return 0;
        check(int(bytes),"collective I/O");
        if(!bytes) throw std::runtime_error("tensor peer closed its cable");
        size_t left=bytes;
        while(left) {
            auto& item=slices[first];
            auto used=std::min(left,item.iov_len);
            item.iov_base=static_cast<char*>(item.iov_base)+used;
            item.iov_len-=used;
            left-=used;
            if(!item.iov_len) ++first;
        }
        return bytes;
    }
};
struct Link {
    Socket channel, listener;
    Transfer up, down;
    uint64_t sent=0, received=0;
};
void open_links(std::vector<Link>& links,int rank,const std::vector<int>& peers,
                const std::vector<std::string>& local,
                const std::vector<std::string>& remote,int port) {
    for(size_t i=0;i<peers.size();++i) if(peers[i]<rank) {
        auto& s=links[i].listener;
        s.create();
        auto addr=endpoint(local.at(i),port);
        check(bind(s.fd,reinterpret_cast<sockaddr*>(&addr),sizeof(addr)),"bind TB4");
        check(listen(s.fd,1),"listen TB4");
    }
    for(size_t i=0;i<peers.size();++i) if(peers[i]>rank) {
        auto& s=links[i].channel;
        auto addr=endpoint(remote.at(i),port);
        const auto end=Clock::now()+std::chrono::seconds(90);
        for(;;) {
            s.create();
            s.option(IPPROTO_TCP,TCP_CONNECTIONTIMEOUT,4);
            if(connect(s.fd,reinterpret_cast<sockaddr*>(&addr),sizeof(addr))==0) break;
            if(Clock::now()>=end) check(-1,"connect TB4");
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
    }
    for(size_t i=0;i<peers.size();++i) {
        auto& t=links[i];
        if(peers[i]<rank) {
            pollfd event{t.listener.fd,POLLIN,0};
            if(poll(&event,1,90000)<=0) throw std::runtime_error("waiting for tensor peer");
            t.channel.fd=accept(t.listener.fd,nullptr,nullptr);
            check(t.channel.fd,"accept TB4");
            close(t.listener.fd); t.listener.fd=-1;
        }
        t.channel.configure();
    }
}
struct Stage {
    Rows outgoing, incoming;
    Stage(int count):outgoing(count), incoming(count) {}
};
class TensorGroup final : public ds::detail::GroupImpl {
    int rank_, count_;
    FeatureCycle cycle;
    std::vector<Link> links;
    std::vector<Stage> stages;
    std::vector<pollfd> polls;
    std::vector<float> scratch;
    // An interval is owned locally (positive, one based) or merely passes
    // through this vertex on the way to a member of another feature column.
    std::vector<int> slots, routed;
    std::vector<std::vector<float>> relay;
    int stripes=0;
    uint64_t calls=0, reduced=0, nanos=0;
    void exchange() {
        for(;;) {
            bool pending = false;
            for(size_t i=0;i<links.size();++i) {
                const auto& t=links[i];
                short what=(t.up.active()?POLLOUT:0)|(t.down.active()?POLLIN:0);
                polls[i]={t.channel.fd,what,0};
                pending|=what!=0;
            }
            if (!pending) return;
            int result = poll(polls.data(),polls.size(),90000);
            if(result<0 && errno==EINTR) continue;
            check(result,"group poll");
            if(!result) throw std::runtime_error("tensor peer did not complete the exchange");
            for(size_t i=0;i<links.size();++i) {
                auto& t=links[i];
                auto r=polls[i].revents;
                if(r&POLLOUT) t.sent+=t.up.advance(t.channel.fd,true);
                if(r&POLLIN) t.received+=t.down.advance(t.channel.fd,false);
                if((r&(POLLERR|POLLHUP|POLLNVAL)) && (t.up.active()||t.down.active()))
                    throw std::runtime_error("cable closed during tensor reduction");
            }
        }
    }
    enum class Phase { Both, Scatter, Gather };
    void reduce(float *data, size_t length, Phase phase=Phase::Both) {
        const auto start=Clock::now();
        auto begin = [&](int i){return length*i/stripes;};
        auto part = [&](int k){return std::abs(slots[k])-1;};
        auto span = [&](int k){int i=part(k);return begin(i+1)-begin(i);};
        auto buffer = [&](int k){return slots[k]>0 ? data+begin(part(k)) : relay[k].data();};
        for(int k:routed) relay[k].assign(span(k),0.f);
        // Stage lists are in destination order on both ends of every cable.
        for(bool outward : {false,true}) {
            if(outward ? phase==Phase::Scatter : phase==Phase::Gather) continue;
            for(size_t d=0;d<stages.size();++d) {
                const auto& s=stages[outward ? d : stages.size()-1-d];
                size_t cursor=0;
                if(!outward) {
                    size_t need=0;
                    for(auto& row:s.incoming) for(int k:row) need+=span(k);
                    if(need>scratch.size()) scratch.resize(need);
                }
                for(size_t i=0;i<links.size();++i) {
                    auto& t=links[i];
                    t.up.reset(); t.down.reset();
                    for(int k:(outward?s.incoming:s.outgoing)[i])
                        if(span(k)) t.up.add(buffer(k),span(k));
                    for(int k:(outward?s.outgoing:s.incoming)[i]) {
                        if(span(k)) t.down.add(outward?buffer(k):scratch.data()+cursor,span(k));
                        cursor+=span(k);
                    }
                }
                exchange();
                if(!outward) {
                    cursor=0;
                    for(auto& row:s.incoming) for(int k:row) {
                        if(span(k)) vDSP_vadd(buffer(k),1,scratch.data()+cursor,1,buffer(k),1,span(k));
                        cursor+=span(k);
                    }
                }
            }
        }
        ++calls; reduced+=length*sizeof(float);
        nanos+=std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-start).count();
    }
public:
    TensorGroup(int rank, int count, int port, const std::vector<int>& peers,
                const std::vector<std::string>& local, const std::vector<std::string>& remote,
                const Rows& plan, const std::vector<int>& slices)
       : rank_(rank), count_(count), links(peers.size()), polls(peers.size()),
         slots(slices),relay(slices.size()) {
        std::vector<bool> used(slots.size(),false);
        for(int i:slots) stripes=std::max(stripes,std::abs(i));
        for(auto& r:plan) {
            while(stages.size()<size_t(r.at(0))) stages.emplace_back(links.size());
            if(r.at(1)<0) continue;
            used.at(r[3])=true;
            auto& s=stages[r[0]-1];
            (r.at(2)?s.outgoing:s.incoming).at(r[1]).push_back(r.at(3));
        }
        for(int k=0;k<count;++k) if(used[k] && slots[k]<0) routed.push_back(k);
        open_links(links,rank,peers,local,remote,port);
    }
    // Relay vertices do not count as contributors to another team's sum.
    int rank() override {return slots[rank_]-1;}
    int size() override {return stripes;}
    // Stage one immutable shard per producer, in bounded strips, over the
    // outward half of the same trees. Used only before MLX dispatch.
    std::vector<float> distribute(const char* src,size_t n,size_t width) {
        if (width%sizeof(float) || width<n) throw std::invalid_argument("invalid strip");
        std::vector<float> buffer(width*count_/sizeof(float));
        std::memcpy(buffer.data()+rank_*(width/sizeof(float)),src,n);
        {
            size_t words=width/sizeof(float);
            for(auto& s: stages) {
                for(size_t i=0;i<links.size();++i) {
                    auto& t=links[i];
                    t.up.reset(); t.down.reset();
                    for(int k:s.incoming[i]) t.up.add(buffer.data()+k*words,words);
                    for(int k:s.outgoing[i]) t.down.add(buffer.data()+k*words,words);
                }
                exchange();
            }
        }
        return buffer;
    }
    mx::Stream communication_stream(mx::StreamOrDevice s) override {
        return mx::to_stream(s,mx::Device::cpu);
    }
    void all_sum(const mx::array& input,mx::array& output,mx::Stream stream) override {
        if(input.dtype()==mx::bfloat16) {
            auto *a=input.data<uint16_t>();
            auto *b=output.data<uint16_t>();
            auto& enc=mx::cpu::get_command_encoder(stream);
            enc.set_input_array(input);
            enc.set_output_array(output);
            enc.dispatch([a,b,this,n=input.size()] {
                auto start=Clock::now();
                cycle.sum(a,b,n,links,[&]{exchange();});
                ++calls; reduced+=n*sizeof(uint16_t);
                nanos+=std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-start).count();
            });
            return;
        }
        if(input.dtype()!=mx::float32) throw std::runtime_error("tensor sum uses float32");
        auto *src=input.data<float>();
        auto *dst=output.data<float>();
        auto& enc=mx::cpu::get_command_encoder(stream);
        enc.set_input_array(input);
        enc.set_output_array(output);
        enc.dispatch([src,dst,this,n=input.size()]{
            if(src!=dst) memcpy(dst,src,n*sizeof(float));
            reduce(dst,n);
        });
    }
    void sum_scatter(const mx::array& input,mx::array& output,mx::Stream stream) override {
        auto *src=input.data<float>();
        auto *dst=output.data<float>();
        auto& enc=mx::cpu::get_command_encoder(stream);
        enc.set_input_array(input);
        enc.set_output_array(output);
        enc.dispatch([src,dst,this,n=input.size(),chunk=output.size()]{
            std::vector<float> temp(src,src+n);
            reduce(temp.data(),n,Phase::Scatter);
            memcpy(dst,temp.data()+rank()*chunk,chunk*sizeof(float));
        });
    }
    void all_gather(const mx::array& input,mx::array& output,mx::Stream stream) override {
        auto *src=input.data<float>();
        auto *dst=output.data<float>();
        auto& enc=mx::cpu::get_command_encoder(stream);
        enc.set_input_array(input);
        enc.set_output_array(output);
        enc.dispatch([src,dst,this,n=output.size(),chunk=input.size()]{
            memcpy(dst+rank()*chunk,src,chunk*sizeof(float));
            reduce(dst,n,Phase::Gather);
        });
    }
    void prepare_cycle(const std::vector<int>& peers) {
        cycle.prepare(rank_,peers);
        for (auto& t:links) {t.up.slices.reserve(4);t.down.slices.reserve(4);}
    }
    uint64_t sent() const {
        uint64_t n=0;
        for (auto& link:links) n+=link.sent;
        return n;
    }
    std::vector<uint64_t> metrics() const {
        size_t words=scratch.capacity();
        for(const auto& v:relay)words+=v.capacity();
        std::vector<uint64_t> result={calls,reduced,nanos,words*sizeof(float)};
        for(auto& link:links) result.insert(result.end(),{link.sent,link.received});
        return result;
    }
    [[noreturn]] static void unused(){throw std::logic_error("unsupported mesh operation");}
    std::shared_ptr<GroupImpl> split(int,int) override {unused();}
    void send(const mx::array&,int,mx::Stream) override {unused();}
    void recv(mx::array&,int,mx::Stream) override {unused();}
    void all_max(const mx::array&,mx::array&,mx::Stream) override {unused();}
    void all_min(const mx::array&,mx::array&,mx::Stream) override {unused();}
};
}
