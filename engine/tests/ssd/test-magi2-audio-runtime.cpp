// SPDX-License-Identifier: Apache-2.0
#include "../../src/models/magi2-audio-runtime.h"
#include "../../src/models/magi2-audio-source.h"
#include "llama.h"
#include "../../src/ssd/cpu-runtime.h"
#include "ggml.h"
#include "ggml-cpu.h"
#include "ggml-backend.h"
#include "ggml-ssd/host/arbiter.h"
#include "ggml-ssd/settings/settings.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
#include <set>
#include <stdexcept>
#include <vector>

namespace {
void require(bool ok,const char * msg) { if (!ok) { throw std::runtime_error(msg); } }

void topology(size_t l) {
    int64_t n=int64_t(l), c=64;
    std::set<std::string> used;
    int peak=0;
    for (int i=0;i<7;++i) {
        std::unique_ptr<ggml_context,decltype(&ggml_free)> ctx(
                ggml_init({32u<<20,nullptr,true}),ggml_free);
        require(bool(ctx),"audio topology metadata");
        std::map<std::string,ggml_tensor *> weights;
        for (const auto & spec:llama_magi2::magi2_audio_decoder_specs()) {
            int64_t ne[4]={1,1,1,1};
            std::reverse_copy(spec.shape.begin(),spec.shape.end(),ne);
            weights.emplace(spec.name,ggml_new_tensor(ctx.get(),GGML_TYPE_F32,int(spec.shape.size()),ne));
        }
        auto lookup=[&](const std::string & name)->ggml_tensor * {
            const auto it=weights.find(name);
            if (it==weights.end()) { return nullptr; }
            used.insert(name); return it->second;
        };
        auto * x=ggml_new_tensor_2d(ctx.get(),GGML_TYPE_F32,n,c);
        auto * y=llama_magi2::build_magi2_audio_stage(ctx.get(),x,static_cast<llama_magi2::magi2_audio_stage>(i),lookup);
        require(y && ggml_is_matrix(y),"full Stable Audio stage geometry");
        auto * g=ggml_new_graph_custom(ctx.get(),32768,false);
        ggml_build_forward_expand(g,y);
        const int nodes=ggml_graph_n_nodes(g);
        peak=std::max(peak,nodes);
        require(nodes+16<=4096,"Stable Audio stage exceeds existing 4096-node scheduler");
        n=y->ne[0]; c=y->ne[1];
    }
    require(n==2048*int64_t(l)&&c==2&&used.size()==182,"all decoder tensor topology");
    std::printf("Stable Audio topology L=%zu: %zu true parameters, [%lld,%lld], peak stage nodes=%d; metadata only\n",
                l,used.size(),(long long)n,(long long)c,peak);
}
} // namespace

int main(int argc,char ** argv) {
    try {
        topology(1); topology(250);
        if (argc==1) { return 0; }
        if (argc!=2 && !(argc==3&&std::strcmp(argv[2],"--raw")==0)) {
            throw std::invalid_argument("usage: test-magi2-audio-runtime <decoder-manifest> [--raw]");
        }
        // Same shared admission API and one-thread CPU scheduler, like the
        // native Turbo fixture. Routed expert metadata stays unread.
        std::unique_ptr<ggml_backend,decltype(&ggml_backend_free)> cpu(ggml_backend_cpu_init(),ggml_backend_free);
        require(bool(cpu),"CPU init");
        ggml_backend_cpu_set_n_threads(cpu.get(),1);
        ggml_backend_t backends[]={cpu.get()};
        ggml_backend_buffer_type_t bufts[]={ggml_backend_cpu_buffer_type()};
        std::unique_ptr<ggml_backend_sched,decltype(&ggml_backend_sched_free)> sched(
                ggml_backend_sched_new(backends,bufts,1,4096,false,false),ggml_backend_sched_free);
        require(bool(sched),"native scheduler");
        auto configured=ssd::settings::parse("","");
        require(bool(configured),"settings");
        auto arbiter=std::make_shared<ssd::host::process_arbiter>();
        auto client=arbiter->make_client();
        require(bool(client),"host admission client");
        ssd::runtime_services services{};
        services.host=client.value.get();
        std::unique_ptr<ggml_context,decltype(&ggml_free)> metadata(
                ggml_init({ggml_tensor_overhead()*4,nullptr,true}),ggml_free);
        std::array<ggml_tensor *,3> roles{};
        for (auto & t:roles) {
            t=ggml_new_tensor_3d(metadata.get(),GGML_TYPE_F32,2,2,1);
            ggml_set_name(t,"fixture_unread_expert");
        }
        ssd::store::source_view unread;
        unread.resolve=[](void *,const char *,int,size_t n,int64_t,int *fd,uint64_t *off,size_t *logical) noexcept {
            *fd=0;*off=0;*logical=n;return true;
        };
        const std::vector<ssd::store::expert_layout::routed_layer> routed{{0,{roles[0],roles[1],roles[2]}}};
        llama_ssd_cpu_sink_runtime runtime(1,routed,configured.value,services,unread);
        runtime.bind_provider(ggml_backend_cpu_reg());
        std::array<float,64> latent{};
        for (size_t i=0;i<latent.size();++i) { latent[i]=float(int(i%13)-6)*.025f; }
        const auto progress=[](llama_magi2::magi2_audio_stage s,uint64_t us) {
            std::printf("Stable Audio stage %d: %llu us graph wall\n",int(s),(unsigned long long)us);
            std::fflush(stdout);
        };
        const bool raw=argc==3;
        std::vector<float> pcm(raw?4096:3528);
        const auto stats=raw ?
            llama_magi2::run_magi2_audio_native_raw(runtime,sched.get(),cpu.get(),argv[1],1,
                latent.data(),latent.size(),pcm.data(),pcm.size(),32768,progress) :
            llama_magi2::run_magi2_audio_native_pcm(runtime,sched.get(),cpu.get(),argv[1],1,
                latent.data(),latent.size(),pcm.data(),pcm.size(),32768,progress);
        require(stats.stages==7&&stats.raw_samples_per_channel==2048&&
                (!raw?stats.pcm_samples_per_channel==1764:true),"complete PCM shape");
        double sum[2]{},sq[2]{},difference=0;
        const size_t samples=pcm.size()/2;
        for (size_t i=0;i<samples;++i) {
            float L=raw?pcm[i]:pcm[2*i],R=raw?pcm[samples+i]:pcm[2*i+1];
            require(std::isfinite(L)&&std::isfinite(R),"nonfinite decoded PCM");
            sum[0]+=L;sum[1]+=R;sq[0]+=double(L)*L;sq[1]+=double(R)*R;
            difference+=std::abs(double(L)-R);
        }
        require(sq[0]>0&&sq[1]>0&&difference>0,"nontrivial independent stereo PCM");
        require(runtime.calls==0&&runtime.read_requests==0,"unexpected expert computation");
        std::printf("real Stable Audio native CPU %s: stereo samples/ch=%zu sum=(%.9g,%.9g) sq=(%.9g,%.9g) channel_absdiff=%.9g stages=%llu load_us=%llu graph_wall_us=%llu readback_us=%llu resample_us=%llu resident=%zu persistent=%zu graph_peak=%zu\n",
            raw?"raw planar":"44.1kHz interleaved",samples,sum[0],sum[1],sq[0],sq[1],difference,
            (unsigned long long)stats.stages,(unsigned long long)stats.resident_load_us,
            (unsigned long long)stats.graph_wall_us,(unsigned long long)stats.readback_us,
            (unsigned long long)stats.resample_us,stats.resident_bytes,stats.peak_persistent_bytes,stats.peak_graph_bytes);
        return 0;
    } catch(const std::exception & ex) {
        std::fprintf(stderr,"test-magi2-audio-runtime: %s\n",ex.what());return 1;
    }
}
