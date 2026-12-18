// Included beside run_serve so both protocols share the sampler and tokenizer.
struct ActiveImage {
    int pos = 0, mtp = 0;
    std::vector<uint8_t> bytes;
};
struct ActiveRequest {
    bool used = false;
    std::vector<int> prompt;
    int read = 0, next = 0, emitted = 0, limit = 0, top_k = 0, reused = 0;
    float temperature = 0, top_p = 1, min_p = 0.005f;
    std::mt19937_64 rng;
    ActiveImage image;
};
struct ParkedPrefix {
    std::vector<int> ids;
    ActiveImage image;
    size_t cost() const { return ids.size()*sizeof(int) + image.bytes.size(); }
};

int run_slots(NcEngine& eng, const NcEngineOpts& opts, int count, int cache_mib) {
    std::vector<ActiveRequest> slots(count);
    std::list<ParkedPrefix> prefixes;
    size_t cache_used = 0, budget = size_t(cache_mib) << 20;
    int owner = -1;
    unsigned evictions = 0;
    auto cache_event = [&](const char* event, int tokens) {
        std::fprintf(stderr, "conversation cache: %s %d tokens parked=%zu bytes=%zu evictions=%u\n",
                     event,tokens,prefixes.size(),cache_used,evictions);
    };
    auto save = [&](ActiveImage& image, std::string& err) {
        image.pos = eng.cur_pos();
        image.mtp = eng.active_mtp_position();
        size_t bytes = 0;
        for (const auto& region : eng.prefix_regions(image.pos, image.mtp)) bytes += region.bytes;
        image.bytes.resize(bytes);
        return eng.transfer_prefix(image.pos, image.bytes, false, err, image.mtp);
    };
    auto restore = [&](ActiveImage& image, std::string& err) {
        return eng.transfer_prefix(image.pos, image.bytes, true, err, image.mtp);
    };
    std::cout << "INFO engine=strata-nemochonk-slots arch=nemochonk backend=cuda gpus="
              << eng.placement().num_gpus << " batch_slots=" << count << " conversation_cache_mib=" << cache_mib
              << " conversation_cache_slots=8\nREADY " << opts.max_ctx << " 2" << std::endl;
    std::string line;
    while (std::getline(std::cin,line)) {
        std::istringstream stream(line);
        std::string op, err;
        int id;
        stream >> op;
        if (op == "QUIT" || op == "EXIT") break;
        if (!(stream >> id) || id < 0 || id >= count) {
            std::cout << "ERR invalid slot command" << std::endl;
            continue;
        }
        auto& s = slots[id];
        try {
            if (op == "FREE") {
                if (owner == id) owner = -1;
                s = ActiveRequest{};
                std::cout << "OK" << std::endl;
                continue;
            }
            if (op == "OPEN") {
                uint64_t seed;
                std::string csv;
                if (s.used || !(stream >> s.limit >> s.temperature >> s.top_p >> s.min_p >> s.top_k >> seed >> csv))
                    throw std::runtime_error("invalid admission");
                s.prompt = parse_csv_ints(csv);
                if (s.prompt.empty() || s.limit < 1 || s.prompt.size()+s.limit-1 > size_t(opts.max_ctx))
                    throw std::runtime_error("invalid context budget");
                s.used = true;
                s.rng.seed(seed);
                std::cout << "OK" << std::endl;
                continue;
            }
            if (op != "RUN" || !s.used) throw std::runtime_error("unknown slot operation");
            if (owner != id) {
                if (owner >= 0 && !save(slots[owner].image, err)) throw std::runtime_error(err);
                if (s.image.pos) {
                    if (!restore(s.image,err)) throw std::runtime_error(err);
                } else {
                    eng.reset_state();
                    auto best = prefixes.end();
                    for (auto it = prefixes.begin(); it != prefixes.end(); ++it)
                        if (it->ids.size()+8 <= s.prompt.size() && it->ids.size() > size_t(s.read)
                            && std::equal(it->ids.begin(),it->ids.end(),s.prompt.begin())) {
                            best = it;
                            s.read = int(it->ids.size());
                        }
                    if (best != prefixes.end()) {
                        if (!restore(best->image,err)) throw std::runtime_error(err);
                        s.reused = s.read;
                        prefixes.splice(prefixes.begin(), prefixes, best);
                        cache_event("restored",s.read);
                    }
                }
                owner = id;
            }
            std::vector<float> logits;
            std::vector<int> output;
            const int total = int(s.prompt.size());
            if (s.read < total) {
                int boundary = budget && total >= 1032 ? (total-8)/opts.max_chunk*opts.max_chunk : 0;
                int target = s.read < boundary ? boundary : total;
                int take = std::min(target-s.read, 1024);
                if (target == total && total-s.read-take == 1) --take;
                bool final = s.read+take == total;
                bool sample = s.temperature > 0;
                if (!eng.forward_tokens(s.prompt.data()+s.read,take,final && sample,
                        final && sample ? &logits : nullptr,final ? &s.next : nullptr,err,s.read > 0))
                    throw std::runtime_error(err);
                s.read += take;
                if (s.read == boundary && boundary > s.reused) {
                    ParkedPrefix p;
                    if (!save(p.image,err)) throw std::runtime_error(err);
                    p.ids.assign(s.prompt.begin(),s.prompt.begin()+boundary);
                    if (p.cost() <= budget) {
                        while (!prefixes.empty() && (cache_used+p.cost()>budget || prefixes.size()>=8)) {
                            cache_used-=prefixes.back().cost();
                            prefixes.pop_back();
                            ++evictions;
                        }
                        cache_used+=p.cost();
                        prefixes.push_front(std::move(p));
                        cache_event("parked",boundary);
                    }
                }
                if (final) {
                    if (sample) s.next=sample_logits(logits,s.temperature,s.top_p,s.min_p,s.top_k,s.rng);
                    output.push_back(s.next);
                }
            } else {
                while (output.size() < 12 && s.emitted+int(output.size()) < s.limit) {
                    std::vector<int> next;
                    if (opts.load_mtp && s.temperature <= 0) {
                        if (!eng.step_mtp_greedy(s.next,opts.mtp_depth,next,err)) throw std::runtime_error(err);
                    } else {
                        if (!eng.forward_tokens(&s.next,1,s.temperature>0,s.temperature>0?&logits:nullptr,&s.next,err))
                            throw std::runtime_error(err);
                        if (s.temperature>0) s.next=sample_logits(logits,s.temperature,s.top_p,s.min_p,s.top_k,s.rng);
                        next.push_back(s.next);
                    }
                    for (int token : next) {
                        s.next=token;
                        output.push_back(token);
                        if (token==TekkenTokenizer::ID_EOS || s.emitted+int(output.size())>=s.limit) break;
                    }
                    if (s.next==TekkenTokenizer::ID_EOS) break;
                }
            }
            s.emitted+=int(output.size());
            std::cout << "SLICE " << s.read << " " << s.reused << " "
                      << (s.emitted>=s.limit || (!output.empty() && s.next==TekkenTokenizer::ID_EOS));
            for (int t : output) std::cout << " " << t;
            std::cout << std::endl;
        } catch (const std::exception& error) {
            if (op == "OPEN") {
                std::cout << "REJECT " << error.what() << std::endl;
                continue;
            }
            // A failed GPU transfer leaves the shared physical state uncertain.
            // Fail all outstanding work rather than continue with another chat's state.
            std::cerr << "slot engine: " << error.what() << std::endl;
            return 1;
        }
    }
    return 0;
}
