// Isolated native test: bounded scalar receipts, published only after drain.
#pragma once
#include "fixed-work-v1.h"
#include "same-run-window.h"
#include "telemetry.h"
#include <stdexcept>
#include <string>
namespace ssd::clock_closure {
inline void publish_window(same_run_data & h, telemetry::writer & events) {
    if (!h.native_drain_verified || !h.start_ns || h.stop_ns<=h.start_ns || h.final_written) {
        throw std::runtime_error("missing proved terminal full40 clock/drain receipt");
    }
    // None of the ordinary per-layer telemetry or the bulk detailed records
    // can reach the trace SSD before the checked clock and native drain.
    const auto flushed=events.commit_private_spool_after_drain();
    if (!flushed) throw std::runtime_error(flushed.error);
    using std::to_string;
    const auto event=[&](const std::string & name,const std::string & text) {
        auto ok=events.event("ssd.probe.same_run."+name,text);
        if (!ok) { throw std::runtime_error(ok.error); }
    };
    const auto append=[](std::string & s,std::initializer_list<uint64_t> vars) {
        s+="[";
        bool first=true;
        for (auto x:vars) {
            if(!first) s+=",";
            first=false;s+=to_string(x);
        }
        s+="]";
    };
    const auto flag=[](bool x) {return x?"true":"false";};
    const auto envelope=[&](int layer,bool complete) {
        return "{\"layer\":"+to_string(layer)+",\"complete\":"+flag(complete)+",\"rows\":[";
    };
    bool complete=true;
    for(size_t i=0;i<h.main.size();++i) {
        auto & m=h.main[i];complete=complete&&m.complete;
        const auto stage=i==0?"pre_adapter":i+1==main_scope_count?"post_adapter_solver":"block";
        std::string line="{\"layer\":"+to_string(int(i)+preadapter_layer)+",\"stage\":\""+stage+
            "\",\"complete\":"+flag(m.complete)+",\"host\":[";
        for (size_t j=0;j<m.host.size();++j) { if (j) line+=",";line+=to_string(m.host[j]); }
        line+="],\"rows\":[";
        for(size_t j=0;j<m.used;++j) {
            if (j) line+=",";
            const auto & v=m.commands[j];
            append(line,{v.begin,v.end,v.kind,v.phase});
        }
        event("main",line+"]}");
    }
    for(unsigned i=0;i<h.io.size();++i) {
        const auto & d=h.io[i];
        const auto & g=h.device[i];
        const int layer=int(i)+2;
        complete=complete&&d.closed&&g.closed;
        event("routed","{\"layer\":"+to_string(layer)+",\"complete\":"+flag(d.closed&&g.closed)+
            ",\"custom_enter_ns\":"+to_string(d.custom_enter)+",\"work_ready_ns\":"+to_string(d.work_list_ready)+
            ",\"custom_leave_ns\":"+to_string(d.custom_leave)+",\"role_count\":"+to_string(d.checked)+
            ",\"cpu_direct_experts\":"+to_string(d.cpu_count)+",\"gpu_direct_experts\":"+to_string(d.gpu_count)+
            ",\"cpu_experts\":"+to_string(d.cpu_math_count)+",\"graphs\":"+to_string(g.graphs)+
            ",\"commands\":"+to_string(g.used)+
            ",\"roles_certified\":"+flag(d.roles_closed)+",\"io_wait_certified\":"+flag(d.closed)+
            ",\"metal_certified\":"+flag(g.closed)+",\"role_fault\":"+to_string(d.role_fault)+
            ",\"io_wait_fault\":"+to_string(d.io_wait_fault)+",\"metal_fault\":"+to_string(g.detail_fault)+
            ",\"pending_wait_records\":"+to_string(d.wait_kinds[0])+
            ",\"credit_wait_records\":"+to_string(d.wait_kinds[1])+
            ",\"native_fault_flags\":["+to_string(d.bad_io)+","+to_string(d.bad_cpu)+","+to_string(d.bad_gpu)+
            ","+to_string(g.bad)+"],\"host_graph_records\":"+to_string(g.host_count)+"}");

        if (d.fixed_ring) {
            if (!d.fixed_ingress || !d.fixed_gpu_subtotal || !d.fixed_output || !d.roles_closed)
                throw std::runtime_error("original fixed-work full native digest scope incomplete");
            using fixed_work::hex;
            event("fixed_work","{\"layer\":"+to_string(layer)+
                ",\"ring\":"+to_string(d.fixed_ring)+",\"all_direct\":true"+
                ",\"native_cold_price_sha\":\""+hex(d.fixed_table_sha)+
                "\",\"input_f32_sha\":\""+hex(d.fixed_input_sha)+
                "\",\"router_i32_sha\":\""+hex(d.fixed_route_ids_sha)+
                "\",\"router_weights_f32_sha\":\""+hex(d.fixed_route_weights_sha)+
                "\",\"gpu_subtotal_f32_sha\":\""+hex(d.fixed_gpu_subtotal_sha)+
                "\",\"mixed_output_f32_sha\":\""+hex(d.fixed_output_sha)+"\"}");
        }
        // All chunks capped by rows (and therefore by serialization footprint).
        constexpr unsigned chunk=96;
        unsigned n=0;
        auto rows=envelope(layer,true);
        const auto send_row=[&](const char * kind,std::initializer_list<uint64_t> v) {
            if (n) rows+=",";
            append(rows,v);
            if (++n==chunk) { event(kind,rows+"]}");rows=envelope(layer,true);n=0; }
        };
        const auto flush=[&](const char * kind) {
            if(n) event(kind,rows+"]}");
            rows=envelope(layer,true);n=0;
        };
        if (d.roles_closed) for (size_t j=0;j<d.count;++j) {
            for(unsigned k=0;k<3;++k) {
                const auto & r=d.reads[j][k];
                if(!r.verified) continue;
                const bool gpu=d.gpu[j].set;const auto a=gpu?d.gpu[j]:d.cpu[j];
                send_row("roles",{uint64_t(d.source_ids[j]),k,r.issue_order,r.slot,r.offset,r.asked,
                    r.verified,r.submit_begin,r.submit_return,r.cqe,uint64_t(gpu),a.begin,a.end});
            }
        }
        flush("roles");
        if (d.closed) for(size_t j=0;j<d.io_wait_count;++j) {
            const auto & w=d.io_waits[j];
            send_row("io_wait",{w.kind,w.slot,w.begin,w.end});
        }
        flush("io_wait");
        if (d.roles_closed) for(size_t j=0;j<d.count;++j) {
            for(unsigned k=0;k<2;++k) {
                const auto & w=k?d.gpu_ready[j]:d.cpu_ready[j];
                if(w.set) send_row("ready_wait",{uint64_t(d.source_ids[j]),k,w.begin,w.end});
            }
        }
        flush("ready_wait");
        if (d.roles_closed) for (size_t j=0;j<d.count;++j) {
            const auto & x=d.cpu_math[j];
            if(x.set) send_row("cpu",{uint64_t(d.source_ids[j]),x.begin,x.end});
        }
        flush("cpu");
        if (g.closed) for (size_t j=0;j<g.used;++j) {
            const auto & x=g.commands[j];
            send_row("expert_gpu",{x.graph,x.kind,x.host_commit,x.begin,x.end,x.host_done});
        }
        flush("expert_gpu");
        if (g.closed) for(size_t j=0;j<g.host_count;++j) {
            const auto & x=g.hosts[j];
            send_row("expert_host",{j+1,x.pack_begin,x.pack_end,x.fifo_begin,x.fifo_end});
        }
        flush("expert_host");
    }
    if (h.rolling_residency) for(size_t i=0;i<h.resident.size();++i) {
        std::string line="{\"layer\":"+to_string(i)+",\"mach_ns\":";
        const auto & x=h.resident[i];
        append(line,{x[0],x[1],x[2],x[3]});
        event("resident",line+"}");
    }
    std::string terminal="{\"mach_ns\":";
    append(terminal,{h.terminal[0],h.terminal[1],h.terminal[2],h.terminal[3]});
    event("terminal",terminal+"}");
    event("sealed",std::string("{\"clock\":\"mach_absolute_ns_validated_device_hull\",\"complete\":")+
        flag(complete)+",\"start_ns\":"+to_string(h.start_ns)+",\"stop_ns\":"+to_string(h.stop_ns)+
        ",\"record_bytes\":"+to_string(recorder_bytes)+",\"admitted_payload_bytes\":"+to_string(admitted_recording_bytes)+
        ",\"main_scopes\":"+to_string(main_scope_count)+",\"routed_scopes\":"+to_string(routed_scope_count)+
        ",\"native_drain_verified\":true,\"mixed_operator_attribution\":\"not-inferred\"}");
    h.final_written=true;
}
}  // namespace ssd::clock_closure
