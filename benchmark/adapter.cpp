#include <vc_reader/array.hpp>
#include <vc_reader/zarr.hpp>
#include <vc_reader/grid.hpp>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <stdexcept>
using Clock = std::chrono::steady_clock;
static double elapsed(Clock::time_point t) {
    return std::chrono::duration<double>(Clock::now()-t).count();
}
extern "C" int vcr_measure(
    const char* local, const float* xyz, const float* normal, const uint8_t* valid,
    int h, int w, const float* offsets, int d, int repeats, int mib,
    float* out, uint8_t* inside, int8_t* level, double* init, double* sec,
    char* error, int maxlen) {
    try {
        if (!local || *local!='/' || h<=0 || w<=0 || d<=0 || repeats<=0 || mib<=0)
            throw std::invalid_argument("local absolute path and positive dimensions required");
        auto start=Clock::now();
        vcr::zarr::OpenOptions opt;
        opt.cacheWrites=false;
        opt.offline=true;
        opt.threads=1;
        opt.memoryCache=std::make_shared<vcr::MemoryCache>(size_t(mib)<<20,1,false);
        auto array=vcr::zarr::openArray(local,opt);
        // openArray treats 0 as auto. Its threads are EXTRA workers, not total threads.
        // Replace the idle array before any sample using the exact same native ArraySpec.
        auto spec=array.array->spec();
        spec.threads=0;
        spec.caller_thread_only=true;
        array.array=std::make_unique<vcr::Array>(std::move(spec),opt.memoryCache);
        if(array.array->threads()!=0 || !array.array->spec().caller_thread_only)
            throw std::runtime_error("expected caller-only vc_reader array");
        vcr::grid::Request req;
        req.levels.push_back(vcr::zarr::gridLevel(array));
        req.offsets.assign(offsets,offsets+d);
        req.reportInside=true;
        req.order=1;
        req.pixels=valid;
        vcr::grid::Points points{xyz,normal,w,h};
        *init=elapsed(start);
        const size_t count=size_t(h)*w;
        for(int i=0;i<repeats;++i) {
            start=Clock::now();
            auto result=vcr::grid::sample(points,req);
            sec[i]=elapsed(start);
            const size_t bytes=count*d*sizeof(float);
            if(result.values.size()!=count*d || result.level.size()!=count || result.inside.size()!=count)
                throw std::runtime_error("unexpected vc_reader result dimensions");
            if(i==0) {
                std::memcpy(out,result.values.data(),bytes);
                std::memcpy(inside,result.inside.data(),count);
                std::memcpy(level,result.level.data(),count);
            } else if(std::memcmp(out,result.values.data(),bytes) ||
                      std::memcmp(inside,result.inside.data(),count) ||
                      std::memcmp(level,result.level.data(),count))
                throw std::runtime_error("non-identical repeated vc_reader outputs");
        }
        array.close();
        return 0;
    } catch(const std::exception& e) {std::snprintf(error,maxlen,"%s",e.what());}
    catch (...) {std::snprintf(error,maxlen,"unknown vc_reader failure");}
    return -1;
}
