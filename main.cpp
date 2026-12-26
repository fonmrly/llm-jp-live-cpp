// SPDX-License-Identifier: Apache-2.0
// LLM-jp-Live-v1 adaptation for native inference and validation. See NOTICE.
// LLM-jp-Live-v1. Native 80 ms duplex loop, stdio stream and offline driver.
#include "depth.h"
#include "encoder.h"
#include "language.h"
#include "mimi.h"

#include <llama.h>
#include <nlohmann/json.hpp>
#include <AudioToolbox/AudioToolbox.h>
#include <sys/resource.h>
#include <mach/mach.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <cstdlib>
#include <filesystem>
#include <map>
#include <fstream>
#include <iostream>
#include <charconv>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

using json = nlohmann::json;
using Clock = std::chrono::steady_clock;
using Time = Clock::time_point;
using Samples = std::vector<float>;
static double elapsed(Time start, Time end=Clock::now()) {
    return std::chrono::duration<double,std::milli>(end-start).count();
}

static double rms(const float *x, int n) {
    return std::sqrt(std::inner_product(x,x+n,x,0.0)/n);
}
static double percentile(std::vector<double> x, double p) {
    std::sort(x.begin(),x.end());
    double idx = p*(x.size()-1);
    size_t i = size_t(idx);
    return x[i]+(idx-i)*(x[std::min(i+1,x.size()-1)]-x[i]);
}

struct Frame {
    bool valid = false;
    std::array<float,1920> pcm{};
    json data;
};
struct Session {
    Language llm;
    Encoder encoder;
    Depth depth;
    Mimi mimi;
    std::mt19937 rng;
    unsigned seed;
    int last_semantic = -1, n = 0, total = 0;
    std::vector<double> levels;
    std::string pending;
    Session(const std::string &root, const std::string &model, unsigned seed)
        : llm(root,model), encoder(root+"/encoder.gguf"), depth(root+"/depth.gguf"),
          mimi(root+"/mimi.gguf"), seed(seed) {}

    void new_context() {
        llm.reset(seed);
        n = 0;
        last_semantic = -1;
        rng.seed(seed);
        pending.clear();
    }
    void reset() {
        new_context();
        encoder.reset();
        mimi.reset();
        levels.clear();
        total = 0;
    }
    void warmup() {
        auto t = Clock::now();
        reset();
        const float zero[1480]{};
        for (int i=0;i<4;++i) step(zero);
        std::cerr<<"warmup_ms="<<elapsed(t)<<"\n";
    }
    Frame step(const float *x) {
        const auto t0 = Clock::now();
        Frame f;
        Embedding audio,text;
        encoder.step(x,audio.data());
        const auto t1 = Clock::now();
        const double level = rms(x,1280);
        if (levels.size()==375) levels.erase(levels.begin());
        levels.push_back(level);
        bool voiced = level>std::max(.003,.1*percentile(levels,.95));
        int tok = llm.sample(voiced);
        llm.embed(tok,text.data());
        const auto t2 = Clock::now();
        std::array<int,8> codes;
        depth.step(llm.readout(),text.data(),codes.data(),rng);
        const auto t3 = Clock::now();
        llm.advance(text.data(),audio.data(),codes.data());
        const auto t4 = Clock::now();
        if (last_semantic>=0) {
            auto aligned = codes;
            aligned[0] = last_semantic;
            mimi.step(aligned.data(),f.pcm.data());
            f.valid = true;
        }
        last_semantic = codes[0];
        const auto t5 = Clock::now();
        if (f.valid && !std::all_of(f.pcm.begin(),f.pcm.end(),[](float v){ return std::isfinite(v); }))
            throw std::runtime_error("non-finite Mimi output");
        // Buffer incomplete UTF-8 from byte-fallback tokens across frames.
        pending += llm.piece(tok);
        std::string piece;
        try {
            (void)json(pending).dump();
            piece.swap(pending);
        } catch (const json::type_error &) {
            if (pending.size()>32) pending.clear();
        }
        if (++n==9000) new_context();
        f.data = {{"frame",total++},{"token",tok},{"text",piece},{"codes",codes},{"voiced",voiced},
                  {"in_rms",level},{"out_rms",rms(f.pcm.data(),1920)},{"pcm",f.valid},
                  {"encoder",elapsed(t0,t1)},{"policy",elapsed(t1,t2)},{"depth",elapsed(t2,t3)},
                  {"llm",elapsed(t3,t4)},{"mimi",elapsed(t4,t5)},{"ms",elapsed(t0)}};
        return f;
    }
};

struct Stats {
    std::map<std::string,std::vector<double>> timings;
    unsigned missed = 0;
    void add(const Frame &f) {
        for (const char *key : {"encoder","policy","depth","llm","mimi","ms"}) {
            if (std::strcmp(key,"mimi")==0 && !f.valid) continue;
            timings[key].push_back(f.data[key].get<double>());
        }
        if (f.data["ms"].get<double>()>80) ++missed;
    }
    json report() {
        auto &all = timings["ms"];
        if (all.empty()) return {{"frames",0}};
        rusage u{};
        getrusage(RUSAGE_SELF,&u);
        task_vm_info_data_t vm{};
        mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
        const auto ok = task_info(mach_task_self(), TASK_VM_INFO,(task_info_t)&vm,&count);
        json j = {{"frames",all.size()},{"over_80ms",missed},{"peak_rss_bytes",u.ru_maxrss}};
        if (ok==KERN_SUCCESS) j["phys_footprint_bytes"] = vm.phys_footprint;
        for (auto &[name,t] : timings) {
            double avg = std::accumulate(t.begin(),t.end(),0.)/t.size();
            j[name] = {{"mean",avg},{"p50",percentile(t,.5)},{"p95",percentile(t,.95)},
                       {"p99",percentile(t,.99)},{"max",*std::max_element(t.begin(),t.end())}};
            if (name=="ms") { j["rtf"]=avg/80.; j["fps"]=1000./avg; }
        }
        return j;
    }
};

static void check(OSStatus code) {
    if (code!=noErr) throw std::runtime_error("AudioToolbox status "+std::to_string(code));
}
static Samples read_audio(const std::string &path) {
    auto url = CFURLCreateFromFileSystemRepresentation(nullptr,(const UInt8*)path.data(),path.size(),false);
    ExtAudioFileRef file;
    auto opened = ExtAudioFileOpenURL(url,&file);
    CFRelease(url);
    check(opened);
    std::unique_ptr<OpaqueExtAudioFile,decltype(&ExtAudioFileDispose)> handle(file,ExtAudioFileDispose);
    AudioStreamBasicDescription fmt{16000,kAudioFormatLinearPCM,kAudioFormatFlagsNativeFloatPacked,4,1,4,1,32,0};
    check(ExtAudioFileSetProperty(file,kExtAudioFileProperty_ClientDataFormat,sizeof(fmt),&fmt));
    Samples out;
    float tmp[4096];
    for (;;) {
        UInt32 n = 4096;
        AudioBufferList b{1,{{1,sizeof(tmp),tmp}}};
        check(ExtAudioFileRead(file,&n,&b));
        if (!n) break;
        out.insert(out.end(),tmp,tmp+n);
    }
    return out;
}

static void save_stereo(const std::string &path, const Samples &x, const Samples &y) {
    // Left = user, right = decoded Mimi aligned to its semantic frame.
    auto url = CFURLCreateFromFileSystemRepresentation(nullptr,(const UInt8*)path.data(),path.size(),false);
    AudioStreamBasicDescription fmt{24000,kAudioFormatLinearPCM,kAudioFormatFlagIsSignedInteger|kAudioFormatFlagIsPacked,
                                    4,1,4,2,16,0};
    ExtAudioFileRef file;
    auto created = ExtAudioFileCreateWithURL(url,kAudioFileWAVEType,&fmt,nullptr,kAudioFileFlags_EraseFile,&file);
    CFRelease(url);
    check(created);
    size_t n = (x.size()-200)/1280*1920;
    std::vector<int16_t> pcm(2*n);
    auto to_short=[](float v) {return int16_t(std::lround(std::clamp(v,-1.f,1.f)*32767));};
    for (size_t i=0;i<n;++i) {
        size_t k = i*2/3;
        pcm[2*i] = to_short(x[k]+(x[k+1]-x[k])*(i*2%3)/3.f);
        pcm[2*i+1] = i<y.size() ? to_short(y[i]) : 0;
    }
    AudioBufferList b{1,{{2,UInt32(4*n),pcm.data()}}};
    auto written = ExtAudioFileWrite(file,UInt32(n),&b);
    check(ExtAudioFileDispose(file));
    check(written);
}

static void offline(Session &s, const std::string &in, const std::string &out, double tail) {
    Samples x = read_audio(in), y;
    size_t frames = (x.size()+size_t(tail*16000)+1279)/1280;
    if (!frames || frames>UINT32_MAX/(4*1920)) throw std::runtime_error("invalid duration for WAVE");
    x.resize(1280*frames+200,0.f);
    y.reserve(1920*frames);
    std::ofstream log(out+".jsonl");
    if (!log) throw std::runtime_error("cannot open "+out+".jsonl");
    Stats stats;
    s.reset();
    auto start = Clock::now();
    for (size_t i=0; i<frames; ++i) {
        auto f = s.step(x.data()+1280*i);
        stats.add(f);
        log<<f.data.dump()<<"\n";
        std::cout<<f.data["text"].get<std::string>()<<std::flush;
        if (f.valid) y.insert(y.end(),f.pcm.begin(),f.pcm.end());
        else if (i>0) y.insert(y.end(),1920,0);
    }
    if (!log.flush()) throw std::runtime_error("failed to write frame log");
    auto summary = stats.report();
    summary["loop_ms"] = elapsed(start);
    summary["audio_s"] = frames*.08;
    std::cout<<"\n"<<summary.dump(2)<<std::endl;
    save_stereo(out,x,y);
    if (!(std::ofstream(out+".json")<<summary.dump(2)<<"\n").flush()) throw std::runtime_error("failed to write timing summary");
}

// Each input window reuses the previous 200 samples of lookahead.
// Flush after each packet so a client can operate in lockstep.
static void stream(Session &s) {
    s.reset();
    std::array<float,1480> x;
    size_t kept = 0;
    for (;;) {
        const auto bytes = std::streamsize((x.size()-kept)*sizeof(float));
        std::cin.read(reinterpret_cast<char *>(x.data()+kept),bytes);
        if (std::cin.bad()) throw std::runtime_error("stream input failed");
        if (std::cin.eof() && !std::cin.gcount()) return;
        if (std::cin.gcount()!=bytes) throw std::runtime_error("incomplete PCM frame");
        for (size_t i=kept;i<x.size();++i)
            if (!std::isfinite(x[i]) || std::abs(x[i])>8.f)
                throw std::runtime_error("invalid PCM sample");
        auto f = s.step(x.data());
        std::cout<<f.data.dump()<<"\n";
        if (f.valid) std::cout.write(reinterpret_cast<const char *>(f.pcm.data()),sizeof(f.pcm));
        if (!std::cout.flush()) throw std::runtime_error("stream output failed");
        kept = 200;
        std::copy_n(x.begin()+1280,kept,x.begin());
    }
}

int main(int argc, char **argv) {
    try {
        bool streaming = argc>=4 && std::string(argv[3])=="stream";
        if (streaming ? argc>5 : argc<6 || argc>8 || std::string(argv[3])!="offline") {
            std::cerr<<"Usage: jplive MODEL_DIR MODEL.gguf (offline IN OUT.wav [tail_seconds] | stream) [seed]\n";
            return 2;
        }
        int idx = streaming ? 4 : 7;
        unsigned seed = 0;
        if (argc>idx) {
            const char *end = argv[idx]+std::strlen(argv[idx]);
            auto r = std::from_chars(argv[idx],end,seed);
            if (r.ec!=std::errc{} || r.ptr!=end) throw std::runtime_error("invalid seed");
        }
        double tail = 3.;
        if (!streaming) {
            if (argc>6) {
                size_t used;
                tail = std::stod(argv[6],&used);
                if (used!=std::strlen(argv[6]) || !std::isfinite(tail) || tail<0 || tail>UINT32_MAX/96000.)
                    throw std::runtime_error("invalid tail");
            }
            for (auto suffix : {"", ".json", ".jsonl"}) {
                auto path = std::string(argv[5])+suffix;
                if (std::filesystem::exists(path) && std::filesystem::equivalent(argv[4],path))
                    throw std::runtime_error("input and output must be different paths");
            }
        }
        if (!std::getenv("JPLIVE_VERBOSE")) {
            llama_log_set([](ggml_log_level level, const char *text, void *) {
                if (level==GGML_LOG_LEVEL_WARN || level==GGML_LOG_LEVEL_ERROR) std::fputs(text,stderr);
            },nullptr);
        }
        llama_backend_init();
        {
            auto t = Clock::now();
            Session session(argv[1],argv[2],seed);
            std::cerr<<"load_ms="<<elapsed(t)<<"\n";
            session.warmup();
            if (streaming) stream(session);
            else offline(session,argv[4],argv[5],tail);
        }
        llama_backend_free();
    } catch (const std::exception &e) {
        std::cerr<<"jplive: "<<e.what()<<"\n";
        return 1;
    }
}
