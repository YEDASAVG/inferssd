// SPDX-License-Identifier: Apache-2.0
#include "../../src/ssd/resident-tensors.h"

#include <array>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <stdexcept>

using namespace ssd::resident;
static void need(bool b,const char *why){if(!b)throw std::runtime_error(why);}

struct ledger {
    std::array<int,128> events{};
    size_t n=0;
    int releasing=0;
    void push(int x) noexcept { if(n==events.size())std::terminate();events[n++]=x; }
};

struct test_owner {
    ledger &log;
    int id;
    test_owner(ledger &l,int i):log(l),id(i){}
    ~test_owner(){log.push(id*10+2);}
    test_owner(const test_owner&)=delete;
};
using W=window<test_owner>;
static void before(void*p,const test_owner&o) noexcept {
    auto&l=*static_cast<ledger*>(p);
    if(l.releasing)std::terminate();
    l.releasing=o.id;l.push(o.id*10+1);
}
static void after(void*p) noexcept {
    auto&l=*static_cast<ledger*>(p);
    if(!l.releasing||l.n<2||l.events[l.n-1]!=l.releasing*10+2)std::terminate();
    l.push(l.releasing*10+3);l.releasing=0;
}
static void triplet(const ledger&l,size_t off,int id) {
    need(l.n>=off+3&&l.events[off]==id*10+1&&l.events[off+1]==id*10+2&&l.events[off+2]==id*10+3,
         "release observer/destructor order");
}
static load_ticket begin(W&w,size_t slot,key k) {
    const auto t=w.begin(slot,k);need(t.has_value(),"claim");return *t;
}
static void ready(W&w,const load_ticket&t,ledger&l,int id) {
    auto p=std::make_unique<test_owner>(l,id);
    need(w.publish(t,p,completion::confirmed_finished)==publication::ready&&!p,"publication");
}

static void wrap_and_late_consumers() {
    int source=1;ledger l;W w(2,100,&source,before,after,&l);
    need(w.begin_request(10),"request");
    auto t39=begin(w,0,{10,3,39});ready(w,t39,l,39);
    need(!w.begin(1,{10,3,39}).has_value(),"duplicate live group");
    auto a=w.pin(t39),b=w.pin(t39);
    need(a&&b&&a->owner==b->owner&&a->owner->id==39&&w.pin_count(0)==2,"same owner multi-pin");
    auto t0=begin(w,1,{10,4,0});ready(w,t0,l,40);
    auto n0=w.pin(t0);need(n0&&n0->owner->id==40,"wrap L39->L0");
    need(w.retire(t39)&&w.state(0)==slot_state::retiring&&l.n==0,"retire while pinned");
    need(!w.pin(t39)&&!w.begin(0,{10,4,1}),"retiring slot cannot be repinned or reused");
    need(!w.unpin(a->ticket,completion::unknown)&&w.pin_count(0)==2,"unknown completion cannot release");
    need(w.unpin(a->ticket,completion::confirmed_finished)&&w.pin_count(0)==1&&l.n==0,"first ack still holds");
    need(!w.unpin(a->ticket,completion::confirmed_finished),"duplicate late ack");
    need(w.unpin(b->ticket,completion::confirmed_finished)&&w.state(0)==slot_state::empty&&l.n==3,"last ack releases");
    triplet(l,0,39);
    auto t1=begin(w,0,{10,4,1});need(t1.generation!=t39.generation,"slot generation reused");
    need(!w.retire(t39)&&!w.unpin(b->ticket,completion::confirmed_finished),"stale prior group");
    auto stale=std::make_unique<test_owner>(l,90);
    need(w.publish(t39,stale,completion::confirmed_finished)==publication::refused&&stale&&w.state(0)==slot_state::producing,
         "stale publication cannot steal/release producer object");
    ready(w,t1,l,41);auto p1=w.pin(t1);need(p1&&p1->owner->id==41,"new owner");
    need(w.unpin(n0->ticket,completion::confirmed_not_submitted),"next group checked not submitted");
    need(w.retire(t0)&&w.state(1)==slot_state::empty,"release idle next group");triplet(l,3,40);
    need(!w.finish_request(10)&&w.state(0)==slot_state::retiring&&!w.begin_request(11),"finish waits late consumer");
    need(w.unpin(p1->ticket,completion::confirmed_finished),"final consumer");
    triplet(l,6,41);
    need(w.finish_request(10)&&w.drained()&&!w.begin_request(10),"epoch finality");
    need(w.begin_request(11)&&w.finish_request(11),"next monotonically new request");
    // Refused producer value remains explicitly caller-owned, not a window release.
    need(l.n==9&&stale&&stale->id==90,"stale caller ownership");
    stale.reset();need(l.n==10&&l.events[9]==902,"caller independently destroys stale value");
}

static void cancel_late_producer_and_consumer() {
    int source=1;ledger l;W w(2,200,&source,before,after,&l);
    need(w.begin_request(20),"request");
    auto late=begin(w,0,{20,0,39}); // producer still in flight
    auto current=begin(w,1,{20,1,0});ready(w,current,l,51);
    auto p=w.pin(current);need(p.has_value(),"consumer");
    need(!w.cancel_request(21)&&w.cancel_request(20),"cancel exact owner");
    need(w.state(0)==slot_state::producer_retiring&&w.state(1)==slot_state::retiring&&l.n==0,"cancel retains both owners");
    need(!w.begin(0,{20,1,1})&&!w.pin(current)&&!w.finish_request(20),"closing cannot issue");
    auto prod=std::make_unique<test_owner>(l,50);
    need(w.publish(late,prod,completion::unknown)==publication::refused&&prod&&l.n==0,"late unconfirmed producer");
    need(w.publish(late,prod,completion::confirmed_finished)==publication::discarded&&!prod&&w.state(0)==slot_state::empty,
        "late confirmed producer discarded after cancel");
    triplet(l,0,50);
    need(!w.pin(late)&&!w.finish_request(20)&&!w.unpin(p->ticket,completion::unknown),"consumer still pins cancelled owner");
    need(w.unpin(p->ticket,completion::confirmed_finished)&&w.state(1)==slot_state::empty,"cancel drains checked last consumer");
    triplet(l,3,51);
    need(w.finish_request(20)&&w.begin_request(21),"new request after drain");
    auto fresh=begin(w,0,{21,0,39});
    need(fresh.generation!=late.generation&&!w.retire(late)&&!w.unpin(p->ticket,completion::confirmed_finished),"old request stale");
    auto stale=std::make_unique<test_owner>(l,91);
    need(w.publish(late,stale,completion::confirmed_finished)==publication::refused&&stale,"no ABA publication");
    ready(w,fresh,l,52);
    need(w.finish_request(21)&&w.drained(),"finish unpinned owner");triplet(l,6,52);
    stale.reset();
}

static void failure_and_foreign_tokens() {
    int source=1,other_source=2;ledger l;
    W a(2,300,&source,before,after,&l),b(2,300,&source,before,after,&l);
    need(a.begin_request(30)&&b.begin_request(30),"two independent windows");
    auto t=begin(a,0,{30,7,4}),other=begin(b,0,{30,7,4});
    auto partial=std::make_unique<test_owner>(l,60);
    need(!a.producer_failed(other,partial,completion::confirmed_finished)&&partial,"foreign window");
    auto wrong=t;wrong.source=&other_source;
    need(!a.producer_failed(wrong,partial,completion::confirmed_finished)&&partial,"wrong source");
    wrong=t;++wrong.owner_epoch;
    need(!a.producer_failed(wrong,partial,completion::confirmed_finished)&&partial,"wrong owner epoch");
    wrong=t;++wrong.item.step;
    need(!a.producer_failed(wrong,partial,completion::confirmed_finished)&&partial,"wrong step");
    need(!a.producer_failed(t,partial,completion::unknown)&&partial&&a.state(0)==slot_state::producing,"unconfirmed fail cannot reclaim");
    need(a.cancel_request(30)&&a.state(0)==slot_state::producer_retiring,"cancel in-flight failure");
    need(a.producer_failed(t,partial,completion::confirmed_not_submitted)&&!partial&&a.state(0)==slot_state::empty,"drained partial owner");
    triplet(l,0,60);
    need(!a.producer_failed(t,partial,completion::confirmed_finished),"duplicate producer ack");
    W::owner_ptr none;
    need(b.producer_failed(other,none,completion::confirmed_finished)&&b.state(0)==slot_state::empty,"no partial owner");
    need(a.finish_request(30)&&b.finish_request(30)&&a.drained()&&b.drained(),"both finished");
    need(!a.state(99).has_value()&&a.pin_count(99)==0,"invalid slot query");
}

// Native type seam: the existing admitted tensor set owns a genuine GGML
// metadata context, but no tensor payload or backend buffer is allocated.
// This checks the actual type/move/delete and native name lookup, not GPU or
// runtime admission; producers of real sets must use the existing materializer.
struct native_observation{int before=0,after=0;};
static void native_before(void*p,const llama_ssd_admitted_tensor_set&owner) noexcept {
   auto&n=*static_cast<native_observation*>(p);
   if(!owner.get("metadata-only-resident")||owner.buffer||n.before!=n.after)std::terminate();
   ++n.before;
}
static void native_after(void*p) noexcept {
   auto&n=*static_cast<native_observation*>(p);if(n.before!=n.after+1)std::terminate();++n.after;
}
static void existing_owner_type() {
    int source=1;native_observation n;
    llama_ssd_resident_window w(2,400,&source,native_before,native_after,&n);
    need(w.begin_request(40),"native owner request");
    auto claim=w.begin(1,{40,0,39});need(claim.has_value(),"native owner claim");
    auto actual=std::make_unique<llama_ssd_admitted_tensor_set>();
    actual->ctx.reset(ggml_init({ggml_tensor_overhead()*3,nullptr,true}));
    need(bool(actual->ctx),"native GGML descriptor context");
    auto *t=ggml_new_tensor_1d(actual->ctx.get(),GGML_TYPE_BF16,32);
    ggml_set_name(t,"metadata-only-resident");
    need(t&&!t->data&&!t->buffer,"native metadata only");
    need(w.publish(*claim,actual,completion::confirmed_finished)==publication::ready&&!actual,"real owner move");
    auto p=w.pin(*claim);need(p&&p->owner->get("metadata-only-resident")==t,"borrow exact GGML reference");
    need(!w.finish_request(40)&&n.before==0,"owner survives close with pin");
    need(w.unpin(p->ticket,completion::confirmed_finished)&&n.before==1&&n.after==1,"real owner destructor");
    need(w.finish_request(40)&&w.drained(),"native owner drain");
}

int main(int argc,char**argv){
    // Explicit test-only process mode: test the fail-stop destructor without
    // a core or crashing the parent. The external harness requires exit 77.
    if(argc==2&&!std::strcmp(argv[1],"--expect-fail-stop")){
        std::set_terminate([]() noexcept { std::_Exit(77); });
        int source=1;ledger l;
        W w(1,501,&source,before,after,&l);
        if(!w.begin_request(1)||!w.begin(0,{1,0,0}))return 2;
        return 0; // unresolved producer -> destructor must terminate.
    }
    if(argc==2&&!std::strcmp(argv[1],"--expect-pinned-fail-stop")){
        std::set_terminate([]() noexcept { std::_Exit(77); });
        int source=1;ledger l;
        W w(1,502,&source,before,after,&l);
        if(!w.begin_request(1))return 2;
        auto t=w.begin(0,{1,4,39});
        if(!t)return 3;
        auto owner=std::make_unique<test_owner>(l,39);
        if(w.publish(*t,owner,completion::confirmed_finished)!=publication::ready)return 4;
        auto p=w.pin(*t);
        if(!p||!w.cancel_request(1)||w.finish_request(1))return 5;
        return 0; // unresolved cancelled consumer -> destructor must terminate.
    }
    if(argc!=1)return 2;
    try{
        wrap_and_late_consumers();std::cout<<"PASS L39_to_L0 multi_pin late_ack generation no_ABA\n";
        cancel_late_producer_and_consumer();std::cout<<"PASS cancel retains late producer and consumer; discard confirmed only\n";
        failure_and_foreign_tokens();std::cout<<"PASS failure partial_owner foreign_window/source/epoch/step duplicate\n";
        existing_owner_type();std::cout<<"PASS native admitted_tensor_set type, exact GGML metadata borrow and release\n";
        std::cout<<"SSD_RESIDENT_WINDOW_PASS tests=4 native_graph_compute=0 backend_init=0 payload=0\n";
    }catch(const std::exception&e){std::cerr<<"SSD_RESIDENT_WINDOW_FAIL "<<e.what()<<"\n";return 1;}
}
