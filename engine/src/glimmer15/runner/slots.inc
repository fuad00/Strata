// The model and scratch arrays belong to the TP group. Only request state,
// retained taps and captured graphs are private to each conversation.
struct SlotRank {
    t::Workspace w{};
    t::Config cfg{};
    d::Scratch* buf=nullptr;
    d::Cache* cache=nullptr;
    d::State* state=nullptr;
    int* prompt=nullptr;
    std::unique_ptr<t::Engine> engine;
    std::unique_ptr<Graph> pre,early,tail,decode;

    void exchange(Rank& r) {
        using std::swap;
        swap(w,r.w); swap(cfg,r.cfg);
        swap(buf,r.buf); swap(cache,r.cache); swap(state,r.state);
        swap(prompt,r.prompt); swap(engine,r.engine);
        swap(pre,r.pre); swap(early,r.early); swap(tail,r.tail); swap(decode,r.decode);
    }

    void allocate(Rank& r) {
        cfg=r.cfg;
        w=r.w;
        for(int j=0;j<52;++j){
            size_t bytes=j%4==3?size_t(r.allocation)*80:t::ring*256;
            w.keys[j]=r.mem.alloc<char>(bytes);
            w.values[j]=r.mem.alloc<char>(bytes);
        }
        w.state=r.mem.alloc<t::State>(1);
        w.taps=r.mem.alloc<B>(size_t(r.batch)*5*H);
        prompt=r.mem.alloc<int>(r.allocation);
        state=r.mem.alloc<d::State>(1);
        cache=r.mem.alloc<d::Cache>(5);
        buf=r.mem.alloc<d::Scratch>(1);
    }
};

struct ActiveSlot {
    SlotRank device[2];
    int length=0,limit=0,batch=0,chunks=0,early=0,last=0,tail=0,step=0,generated=0;
    bool started=false,done=false;
    void open(Session& session,const vector<int>& input,int max_new) {
        length=int(input.size());limit=max_new;
        started=done=false;
        step=generated=0;
        batch=session.ranks[0]->batch;
        while(batch>128&&length<batch)batch/=2;
        chunks=(length-1)/batch;
        last=length-chunks*batch;
        tail=last==batch?0:(last-1)/16;
        last-=16*tail;
        early=std::max(0,(length-d::W)/batch);
        session.each([&](Rank& r){
            r.reset(input,limit,"mix","bf16");
            if(early)r.capture(r.early,[&]{r.prefill(batch,false,false);});
            if(chunks>early)r.capture(r.pre,[&]{r.prefill(batch,false,true);});
            if(tail)r.capture(r.tail,[&]{r.prefill(16,false,true);});
            r.capture(r.decode,[&]{r.round(false);});
        });
    }

    vector<int> advance(Session& session) {
        vector<int> tokens;
        if(step<chunks+tail){
            int stop=std::min(step+std::max(1,512/batch),chunks+tail);
            for(;step<stop;++step){
                session.each([&](Rank& r){
                    auto& g=step<early?r.early:step<chunks?r.pre:r.tail;
                    CU(g->replay(r.stream));
                });
            }
            session.sync();
            session.mesh.verify();
            if(step<chunks+tail)return tokens;
        }
        if(!started){
            session.each([&](Rank& r){r.prefill(last,true,true);});
            session.sync();
            int first=session.ranks[0]->anchor();
            require(first==session.ranks[1]->anchor(),"slot anchor mismatch");
            tokens.push_back(first);
            started=true;
        }else{
            session.each([](Rank& r){CU(r.decode->replay(r.stream));});
            session.sync();
            auto& a=*session.ranks[0]->host;
            auto& b=*session.ranks[1]->host;
            require(a.count>=1&&a.count<=16&&a.pos==b.pos&&a.count==b.count&&
                    std::equal(a.emitted_ids,a.emitted_ids+a.count,b.emitted_ids),"slot TP mismatch");
            tokens.assign(a.emitted_ids,a.emitted_ids+a.count);
            done=a.stop_flag;
        }
        generated+=int(tokens.size());
        done=done||generated>=limit||tokens.back()==200001||tokens.back()==200008;
        session.mesh.verify();
        if(done)session.each([&](Rank& r){r.validate(length+generated-1);});
        return tokens;
    }
};

int serve_slots(Session& session,int capacity) {
    require(session.mesh.nr==2&&session.mesh.na==2,"four slots require TP2");
    ActiveSlot slots[4];
    session.each([&](Rank& r){
        for(int i=1;i<4;++i)slots[i].device[r.id].allocate(r);
    });
    int current=0;
    cout<<"READY 4 "<<capacity<<std::endl;
    string line;
    while(std::getline(std::cin,line)){
        if(line=="QUIT")break;
        std::istringstream in(line);
        int id;string op;
        require(bool(in>>op>>id)&&id>=0&&id<4,"invalid slot");
        if(id!=current){
            session.each([&](Rank& r){
                slots[current].device[r.id].exchange(r);
                slots[id].device[r.id].exchange(r);
            });
            current=id;
        }
        auto& slot=slots[id];
        if(op=="OPEN"){
            string body;std::getline(in,body);
            vector<int> ids;int limit;
            if(!parse_request(body,capacity,V,ids,limit)){
                cout<<"ERR invalid token budget"<<std::endl;
                continue;
            }
            slot.open(session,ids,limit);
            cout<<"OK"<<std::endl;
        }else if(op=="STEP"){
            require(slot.length&&!slot.done,"inactive slot");
            auto tokens=slot.advance(session);
            int read=slot.started?slot.length:std::min(slot.step,slot.chunks)*slot.batch+
                     std::max(0,slot.step-slot.chunks)*16;
            cout<<"STEP "<<read<<" "<<int(slot.done);
            for(int token:tokens)cout<<" "<<token;
            cout<<std::endl;
        }else throw std::runtime_error("unknown command");
    }
    return 0;
}
