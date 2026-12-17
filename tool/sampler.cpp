// Fused strict profile interpolation. All buffers are provided by native.py.
// One call owns a single surface tile. There is no global mutable sampler state.
#include <cstdint>
#include <cmath>
#include <algorithm>
#include <limits>
#include <vector>

using I = std::int64_t;
struct Cell {
    const void* data;
    I ny, nx, type;
};
struct Visits {
    I samples=0, profiles=0, alone=0, previous_sample=-1, previous_ray=-1;
};
static inline float load(const Cell& c, I i) {
    return c.type==1 ? static_cast<const std::uint8_t*>(c.data)[i]
                     : static_cast<const float*>(c.data)[i];
}
static inline double lerp(double a,double b,double t) {
    return a+(b-a)*t;
}
static inline float interior(const Cell& c,I i,double z,double y,double x) {
    const I row=c.nx, plane=row*c.ny;
    auto line = [&](I at) { return lerp(load(c,at),load(c,at+1),x); };
    return static_cast<float>(lerp(lerp(line(i),line(i+row),y),
                                   lerp(line(i+plane),line(i+plane+row),y),z));
}

extern "C" int ct_profiles_v2(const I* meta,const Cell* blocks,
    const double* point,const double* normal,const double* offsets,const std::uint8_t* good,
    float* ct,float* support,std::uint8_t* reason,I* stats,I* couples) noexcept {
    const I* dim=meta;
    const I* chunk=meta+3;
    const I* base=meta+6;
    const I* extent=meta+9;
    const I rays=meta[12], depth=meta[13], count=meta[14], rejectzero=meta[15];
    if(count<1 || count>4096 || depth<1 || rays<1) return 1;
    auto identify = [&](I z,I y,I x) {
        const I a=z/chunk[0]-base[0], b=y/chunk[1]-base[1], c=x/chunk[2]-base[2];
        if(a<0||b<0||c<0||a>=extent[0]||b>=extent[1]||c>=extent[2]) return I(-1);
        return (a*extent[1]+b)*extent[2]+c;
    };
    try {
        std::vector<Visits> visits(count);
        const double tmin=*std::min_element(offsets,offsets+depth);
        const double tmax=*std::max_element(offsets,offsets+depth);
        for(I r=0;r<rays;++r) {
            I first=-1, second=-1, needed=0;
            bool blocked=false;
            const double* p=point+3*r;
            const double* n=normal+3*r;
            // Convexity ensures that the entire ray and its interpolation stencil
            // stay inside one block if both extreme positions fit with a +1 margin.
            if(good[r] && !rejectzero) {
                I origin[3];
                bool single=true;
                for(int j=0;j<3;++j) {
                    const double a=p[2-j]+tmin*n[2-j], b=p[2-j]+tmax*n[2-j];
                    const double lo=std::min(a,b), hi=std::max(a,b);
                    if(!(lo>=0 && hi<dim[j]-1)) { single=false; break; }
                    origin[j]=(static_cast<I>(lo)/chunk[j])*chunk[j];
                    if(hi>=origin[j]+chunk[j]-1) { single=false; break; }
                }
                if(single) {
                    const I k=identify(origin[0],origin[1],origin[2]);
                    if(k<0 || k>=count) return 2;
                    const Cell& c=blocks[k];
                    if(!c.data) {
                        auto& v=visits[k];
                        v.samples+=depth;
                        ++v.profiles;
                        ++v.alone;
                        for(I d=0;d<depth;++d) reason[d*rays+r]=4;
                        continue;
                    }
                    if(c.type==1) {
                        for(I d=0;d<depth;++d) {
                            const double t=offsets[d];
                            const double z=p[2]+t*n[2],y=p[1]+t*n[1],x=p[0]+t*n[0];
                            const I iz=static_cast<I>(z),iy=static_cast<I>(y),ix=static_cast<I>(x);
                            const I i=((iz-origin[0])*c.ny+iy-origin[1])*c.nx+ix-origin[2];
                            ct[d*rays+r]=interior(c,i,z-iz,y-iy,x-ix);
                            support[d*rays+r]=1.f;
                        }
                        continue;
                    }
                }
            }
            for(I d=0;d<depth;++d) {
                const I id=d*rays+r;
                auto mark = [&](I k) {
                    auto& v=visits[k];
                    if(v.previous_sample!=id) {
                        ++v.samples;
                        v.previous_sample=id;
                    }
                    if(v.previous_ray!=r) {
                        ++v.profiles;
                        v.previous_ray=r;
                        if(needed==0) first=k;
                        if(needed==1) second=k;
                        ++needed;
                    }
                };
                if(!good[r]) {
                    reason[id]=1;
                    blocked=true;
                    continue;
                }
                const double t=offsets[d];
                const double z=p[2]+t*n[2],y=p[1]+t*n[1],x=p[0]+t*n[0];
                if(!(z>-1 && y>-1 && x>-1 && z<dim[0] && y<dim[1] && x<dim[2])) {
                    reason[id]=2;
                    blocked=true;
                    continue;
                }
                const I iz=static_cast<I>(std::floor(z)),iy=static_cast<I>(std::floor(y)),ix=static_cast<I>(std::floor(x));
                const double dz=z-iz,dy=y-iy,dx=x-ix;
                if(iz>=0 && iy>=0 && ix>=0 && iz+1<dim[0] && iy+1<dim[1] && ix+1<dim[2]) {
                    const I lz=iz%chunk[0],ly=iy%chunk[1],lx=ix%chunk[2];
                    if(lz+1<chunk[0] && ly+1<chunk[1] && lx+1<chunk[2]) {
                        const I k=identify(iz,iy,ix);
                        if(k<0 || k>=count) return 2;
                        const Cell& c=blocks[k];
                        if(!c.data) {
                            reason[id]=4;
                            mark(k);
                            continue;
                        }
                        if(c.type==1 && !rejectzero) {
                            ct[id]=interior(c,(lz*c.ny+ly)*c.nx+lx,dz,dy,dx);
                            support[id]=1.f;
                            continue;
                        }
                    }
                }
                // A zero fractional part selects one corner on the axis, even at a chunk edge.
                unsigned char bits=0;
                double num=0.,den=0.;
                for(int a=0;a<=(dz!=0.);++a) for(int b=0;b<=(dy!=0.);++b)
                    for(int e=0;e<=(dx!=0.);++e) {
                        const I Z=iz+a,Y=iy+b,X=ix+e;
                        if(Z<0 || Y<0 || X<0 || Z>=dim[0] || Y>=dim[1] || X>=dim[2]) {
                            bits|=2;
                            continue;
                        }
                        I k=identify(Z,Y,X);
                        if(k<0 || k>=count) return 2;
                        const Cell& c=blocks[k];
                        if(!c.data) {
                            bits|=4;
                            mark(k);
                            continue;
                        }
                        const I i=((Z%chunk[0])*c.ny+Y%chunk[1])*c.nx+X%chunk[2];
                        const double v=load(c,i);
                        if(!std::isfinite(v)) { bits|=8; continue; }
                        if(rejectzero && v==0.) { bits|=16; continue; }
                        const double w=(a?dz:1.-dz)*(b?dy:1.-dy)*(e?dx:1.-dx);
                        num+=v*w;
                        den+=w;
                    }
                support[id]=static_cast<float>(den);
                reason[id]=bits;
                if(bits==0) ct[id]=static_cast<float>(num);
                if(bits & ~4) blocked=true;
            }
            if(!blocked && needed==1) ++visits[first].alone;
            if(!blocked && needed==2) {
                couples[2*r]=first<second ? first : second;
                couples[2*r+1]=first<second ? second : first;
            }
        }
        for(I j=0;j<count;++j) {
            stats[j*3]=visits[j].samples;
            stats[j*3+1]=visits[j].profiles;
            stats[j*3+2]=visits[j].alone;
        }
    } catch(...) {return 3;}
    return 0;
}

// Preserve the pixel-centre convention and operation order of profiles.surface.
// The caller supplies one contiguous float64 XYZ mesh for all tiles.
extern "C" int ct_surface(const I* meta,const double* scale,const double* mesh,
                          double* xyz,double* normal) noexcept {
    const I H=meta[0],W=meta[1],y0=meta[2],x0=meta[3],h=meta[4],w=meta[5];
    if(H<4 || W<4 || h<1 || w<1 || y0<0 || x0<0) return 1;
    auto bilinear = [&](double y,double x,double* out) {
        if(!(y>=0 && y<=H-1 && x>=0 && x<=W-1)) return false;
        const I i=std::min(static_cast<I>(y),H-2), j=std::min(static_cast<I>(x),W-2);
        const double a=y-i,b=x-j;
        for(int k=0;k<3;++k) out[k]=0.;
        for(int r=0;r<=1;++r) for(int c=0;c<=1;++c) {
            const double wt=(r?a:1.-a)*(c?b:1.-b);
            if(wt==0.) continue;
            const double* q=mesh+3*((i+r)*W+j+c);
            for(int k=0;k<3;++k) {
                if(!std::isfinite(q[k]) || q[k]<0) return false;
                out[k]+=q[k]*wt;
            }
        }
        return true;
    };
    for(I i=0;i<h;++i) for(I j=0;j<w;++j) {
        const double y=(double(y0)+i+.5)*scale[0], x=(double(x0)+j+.5)*scale[1];
        const double v=std::clamp(y,1.,double(H-3)),u=std::clamp(x,1.,double(W-3));
        double* p=xyz+3*(i*w+j);
        double* n=normal+3*(i*w+j);
        double a[3],b[3],c[3],d[3];
        bool ok=bilinear(y,x,p) && bilinear(v,u+1,a) && bilinear(v,u-1,b)
            && bilinear(v+1,u,c) && bilinear(v-1,u,d);
        if(ok) {
            for(int k=0;k<3;++k) { a[k]-=b[k]; c[k]-=d[k]; }
            n[0]=a[1]*c[2]-a[2]*c[1];
            n[1]=a[2]*c[0]-a[0]*c[2];
            n[2]=a[0]*c[1]-a[1]*c[0];
            const double len=std::sqrt(n[0]*n[0]+n[1]*n[1]+n[2]*n[2]);
            ok=len>1e-10 && std::isfinite(len);
            if(ok) for(int k=0;k<3;++k) n[k]/=len;
        }
        if(!ok) for(int k=0;k<3;++k) p[k]=n[k]=std::numeric_limits<double>::quiet_NaN();
    }
    return 0;
}
