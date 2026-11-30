// SPDX-License-Identifier: Apache-2.0
#include "../../src/ssd/resident-window-native.h"
#include "ggml-backend-impl.h"
#include <array>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <filesystem>
#include <iostream>
#include <new>
#include <stdexcept>
using namespace ssd::resident;
using namespace ssd::host;
static void need(bool ok, const char * why) { if (!ok) throw std::runtime_error(why); }
template<class T> static T checked(ssd::result<T> r) { if(!r) throw std::runtime_error(r.error); return std::move(r.value); }
static void checked(ssd::result<void> r) { if(!r) throw std::runtime_error(r.error); }

// All buffers and backend callbacks are a host test double. The real ggml
// scheduler, allocator, read_resident and process_arbiter contracts are linked.
// No actual backend/device/driver is initialized or computes.
struct fake_domain {
    ggml_backend_buffer_type buft{};
    ggml_backend_device dev{};
    ggml_backend backend{};
    int syncs = 0, allocations = 0, frees = 0;
    fake_domain(bool cpu) {
        buft.context=this; buft.device=&dev;
        buft.iface.get_name=[](ggml_backend_buffer_type_t){return "mock-buft";};
        buft.iface.get_alignment=[](ggml_backend_buffer_type_t){return size_t(64);};
        buft.iface.is_host=[](ggml_backend_buffer_type_t){return false;};
        buft.iface.alloc_buffer=[](ggml_backend_buffer_type_t type,size_t size) -> ggml_backend_buffer_t {
            auto & d=*static_cast<fake_domain*>(type->context);
            void * mem=::operator new(size?size:64,std::align_val_t(64),std::nothrow);
            if(!mem)return nullptr;
            ++d.allocations;
            ggml_backend_buffer_i i{};
            i.get_base=[](ggml_backend_buffer_t b){return b->context;};
            i.free_buffer=[](ggml_backend_buffer_t b){
                ++static_cast<fake_domain*>(b->buft->context)->frees;
                ::operator delete(b->context,std::align_val_t(64));
            };
            i.set_tensor=[](ggml_backend_buffer_t,ggml_tensor*t,const void *p,size_t off,size_t n){
                std::memcpy(static_cast<char*>(t->data)+off,p,n);
            };
            i.get_tensor=[](ggml_backend_buffer_t,const ggml_tensor*t,void *p,size_t off,size_t n){
                std::memcpy(p,static_cast<const char*>(t->data)+off,n);
            };
            return ggml_backend_buffer_init(type,i,mem,size);
        };
        dev.context=this;
        dev.iface.get_type=cpu?+[](ggml_backend_dev_t){return GGML_BACKEND_DEVICE_TYPE_CPU;}:
                                +[](ggml_backend_dev_t){return GGML_BACKEND_DEVICE_TYPE_GPU;};
        dev.iface.get_buffer_type=[](ggml_backend_dev_t d){return &static_cast<fake_domain*>(d->context)->buft;};
        dev.iface.get_memory=[](ggml_backend_dev_t,size_t*f,size_t*t){*f=1<<20;*t=2<<20;};
        dev.iface.supports_buft=[](ggml_backend_dev_t d,ggml_backend_buffer_type_t t){
            return t==&static_cast<fake_domain*>(d->context)->buft;
        };
        backend.context=this;backend.device=&dev;
        backend.iface.get_name=[](ggml_backend_t){return "mock-backend";};
        backend.iface.synchronize=[](ggml_backend_t b){++static_cast<fake_domain*>(b->context)->syncs;};
    }
};

struct trace {
    context_client * host;
    fake_domain * target;
    fake_domain * cpu;
    int before=0, after=0, reset=0, drops=0, checks=0;
    bool can_finish=false, graph_dropped=false, exact_graph=true;
    uint64_t pending_on_free=0;
};
static void before(void *p,const llama_ssd_admitted_tensor_set& o) noexcept {
    auto & t=*static_cast<trace*>(p);
    if(!o.ctx||!o.buffer||t.before!=t.after)std::terminate();
    auto snap=t.host->state();if(!snap)std::terminate();
    t.pending_on_free=snap.value.pending_bytes;
    ++t.before;
}
static void after(void *p) noexcept {
    auto & t=*static_cast<trace*>(p);
    if(t.before!=t.after+1||!t.host->note_known_memory_change())std::terminate();
    ++t.after;
}
static bool exact_graph(void *p) noexcept { return static_cast<trace*>(p)->exact_graph; }
static bool mock_cert(ggml_backend_t b,ggml_backend_buffer_type_t t,blocking_store mode) noexcept {
    return b&&t==ggml_backend_get_default_buffer_type(b)&&mode!=blocking_store::unsupported;
}
static bool fence(void *p) noexcept {
    auto & t=*static_cast<trace*>(p);
    ++t.checks;
    return t.can_finish && t.target->syncs>0 && t.cpu->syncs>0;
}
static bool drop(void *p) noexcept {
    auto & t=*static_cast<trace*>(p);
    if(!t.reset)return false;
    ++t.drops;t.graph_dropped=true;return true;
}
static const ggml_backend_sched_ssd_hooks hooks={
    2,sizeof(ggml_backend_sched_ssd_hooks),
    +[](void*,const ggml_tensor*){return false;},
    +[](void*,ggml_backend_t,const ggml_tensor*const*,ggml_tensor*const*,int){return false;},
    +[](void*,ggml_backend_t,int){return false;},
    +[](void*,ggml_backend_t,int){},
    +[](void*,int){},
    +[](void*,ggml_backend_sched_ssd_copy_stats*){},
    +[](void*p){++static_cast<trace*>(p)->reset;}
};
static uint64_t pending(context_client& c){return checked(c.state()).pending_bytes;}
using spec=ssd::store::safetensor_resident_tensor;
static const spec g39={"L39.fixture",{32},"BF16"},g0={"L0.fixture",{32},"BF16"};
static void check_bytes(const llama_ssd_admitted_tensor_set & owner,const spec& s,unsigned char base) {
    auto * t=owner.get(s.name.c_str());need(t&&t->type==GGML_TYPE_BF16&&ggml_nbytes(t)==64,"exact BF16 extent");
    std::array<unsigned char,64> out{};ggml_backend_tensor_get(t,out.data(),0,out.size());
    for(size_t i=0;i<out.size();++i)need(out[i]==static_cast<unsigned char>(base+i),"raw BF16 fixture bytes");
}
static void run(const ssd::store::source_index& source,bool unified) {
    auto arb=std::make_shared<process_arbiter>();
    auto host=checked(arb->make_client());
    client_config cfg{};cfg.unified=unified; // use stock minimum reserve and margin
    checked(host->configure(cfg));
    fake_domain target(false),cpu(true);trace t{host.get(),&target,&cpu};
    llama_ssd_resident_window w(2,unified?100:200,&source,before,after,&t);
    ggml_backend_t backends[]={&target.backend,&cpu.backend};
    std::unique_ptr<ggml_backend_sched,decltype(&ggml_backend_sched_free)> sched(
        ggml_backend_sched_new(backends,nullptr,2,32,false,false),ggml_backend_sched_free);
    need(bool(sched),"real ggml scheduler");
    ggml_backend_sched_set_ssd_runtime(sched.get(),&hooks,&t);
    need(w.begin_request(1),"request");
    auto a=w.begin(0,{1,0,39}),b=w.begin(1,{1,1,0});need(a&&b,"exact cyclic claims");
    std::array<uint64_t,4> sums{};int calls=0;
    auto take=[&](uint64_t h,uint64_t d){
        need(calls<4,"stock intake only; no double admission");
        sums[size_t(calls++)]=h+d;
        return host->take(h,d,requester::outside);
    };
    auto mode=unified?blocking_store::metal_shared_store:blocking_store::cuda_blocking_store;
    admitted_production<llama_ssd_admitted_tensor_set> prod1,prod2;
    llama_ssd_resident_read_receipt r1,r2;
    need(!registry_store_certificate(&target.backend,&target.buft,mode)
        &&!registry_refs_finished(&target.backend),"missing same-build native capability must HOLD");
    need(!prepare_native_resident_owner(w,*a,blocking_store::unsupported,&target.backend,mock_cert,source,{g39},&target.buft,take,prod1),
        "unsupported path cannot allocate");
    need(prepare_native_resident_owner(w,*a,mode,&target.backend,mock_cert,source,{g39},&target.buft,take,prod1,&r1),"stock read L39");
    const uint64_t resident=sums[0],expect=unified?resident:0;
    need(r1.tensors==1&&r1.read_calls==1&&r1.read_bytes==64&&r1.admitted_bytes==resident&&r1.buffer_bytes==resident,"real producer read receipt L39");
    need(calls==2&&resident>=64&&sums[1]==(4u<<20)&&pending(*host)==expect,"pending after blocking write");
    auto wrong=*a;++wrong.generation;
    need(prod1.publish(w,wrong,completion::confirmed_finished,*host)==publication::refused,"wrong generation retains grant");
    need(prod1.publish(w,*a,completion::unknown,*host)==publication::refused&&pending(*host)==expect,"unknown holds grant");
    need(prod1.publish(w,*a,completion::confirmed_finished,*host)==publication::ready&&pending(*host)==0,"commit+publish");
    auto pin=w.pin(*a);need(pin.has_value(),"pin old owner");
    check_bytes(*pin->owner,g39,0);
    need(w.retire(*a)&&t.before==0,"old graph pins owner");
    need(prepare_native_resident_owner(w,*b,mode,&target.backend,mock_cert,source,{g0},&target.buft,take,prod2,&r2),"stock read L0");
    need(r2.tensors==1&&r2.read_calls==1&&r2.read_bytes==64&&r2.buffer_bytes==resident&&r2.admitted_bytes==resident,"real producer read receipt L0");
    need(calls==4&&sums[2]==resident&&sums[3]==(4u<<20)&&pending(*host)==expect,"one next grant");
    need(prod2.publish(w,*b,completion::confirmed_finished,*host)==publication::ready,"next owner admitted");
    auto p2=w.pin(*b);need(p2.has_value(),"pin L0");check_bytes(*p2->owner,g0,128);
    need(!discharge_native_pin(w,pin->ticket,sched.get(),graph_submission::submitted,exact_graph,fence,drop,&t)
        && t.target->syncs==1&&t.cpu->syncs==1&&t.reset==0&&t.before==0,"void sync insufficient");
    t.can_finish=true;t.exact_graph=false;
    need(!discharge_native_pin(w,pin->ticket,sched.get(),graph_submission::submitted,exact_graph,fence,drop,&t)
        && t.target->syncs==1&&t.reset==0,"wrong graph epoch: cannot touch scheduler");
    t.exact_graph=true;
    need(discharge_native_pin(w,pin->ticket,sched.get(),graph_submission::submitted,exact_graph,fence,drop,&t)
        && t.reset==1&&t.drops==1&&t.after==1&&target.frees==1,"fence then scheduler reset + descriptors then free");
    need(!discharge_native_pin(w,pin->ticket,sched.get(),graph_submission::submitted,exact_graph,fence,drop,&t)
        && t.reset==1,"stale pin cannot reset current graph");
    need(w.cancel_request(1)&&!w.finish_request(1),"cancel retains next owner");
    need(discharge_native_pin(w,p2->ticket,sched.get(),graph_submission::submitted,exact_graph,fence,drop,&t)
        && w.finish_request(1)&&t.after==2&&target.frees==2,"cancel drains existing graph");
    ggml_backend_sched_set_ssd_runtime(sched.get(),nullptr,nullptr);
    need(pending(*host)==0&&prod1.empty()&&prod2.empty()&&w.drained(),"all resources drain");
    // A distinct producer cancellation must free partial materialized resources
    // UNDER the pending grant and then cancel; no external grant is committed.
    need(w.begin_request(2),"second request");
    auto c=w.begin(0,{2,0,0});need(c.has_value(),"second claim");
    auto grant=checked(host->take(64,0,requester::outside));
    auto own=std::make_unique<llama_ssd_admitted_tensor_set>();
    own->ctx.reset(ggml_init({3*ggml_tensor_overhead(),nullptr,true}));
    (void)ggml_new_tensor_1d(own->ctx.get(),GGML_TYPE_BF16,32);
    own->buffer.reset(ggml_backend_alloc_ctx_tensors_from_buft(own->ctx.get(),&target.buft));
    need(own->buffer!=nullptr,"partial owner buffer");
    admitted_production<llama_ssd_admitted_tensor_set> fail;
    need(fail.accept(grant,own)&&!grant&&!own&&pending(*host)==64,"pending partial ownership");
    need(w.cancel_request(2)&&!fail.abandon(w,*c,completion::unknown)&&pending(*host)==64,"unknown cancel retains grant");
    need(fail.abandon(w,*c,completion::confirmed_not_submitted)&&t.pending_on_free==64&&pending(*host)==0
        &&w.finish_request(2)&&target.frees==3,"free before cancel grant");
    std::cout<<(unified?"unified-Metal-contract-mock":"discrete-CUDA-contract-mock")
        <<" PASS resident_admission="<<resident<<" pending_device_charge="<<expect
        <<" staging=4194304 bf16_bytes=128 source_receipt=128/2 frees="<<target.frees<<" actual_gpu=0\n";
}
static std::string write_fixture(const std::filesystem::path & dir) {
    std::filesystem::create_directories(dir);
    std::string h=R"({"L39.fixture":{"dtype":"BF16","shape":[32],"data_offsets":[0,64]},"L0.fixture":{"dtype":"BF16","shape":[32],"data_offsets":[64,128]}})";
    h.append((8-h.size()%8)%8,' ');
    std::ofstream shard(dir/"fixture.safetensors",std::ios::binary);
    for(unsigned bit=0;bit<64;bit+=8)shard.put(char((uint64_t(h.size())>>bit)&0xffu));
    shard<<h;for(unsigned i=0;i<64;++i)shard.put(char(i));for(unsigned i=128;i<192;++i)shard.put(char(i));
    shard.close();need(bool(shard),"write synthetic fixture");
    const auto manifest=dir/"manifest.json";
    std::ofstream map(manifest);
    map<<R"({"weight_map":{"L39.fixture":"fixture.safetensors","L0.fixture":"fixture.safetensors"}})";
    map.close();need(bool(map),"write synthetic manifest");
    return manifest.string();
}
int main(int argc,char**argv) {
    if(argc!=2)return 2;
    ggml_time_init();
    try {
        const auto manifest=write_fixture(argv[1]);
        auto opened=checked(ssd::store::source_index::open_safetensors(manifest,{},{g39,g0}));
        run(*opened,true);run(*opened,false);
        std::cout<<"SSD_NATIVE_RESIDENT_HANDOFF_PASS real_source=1 real_arbiter=1 real_scheduler=1 gpu_init=0 graph_compute=0\n";
    } catch(const std::exception&e) {
        std::cerr<<"FAIL "<<e.what()<<"\n";return 1;
    }
}
