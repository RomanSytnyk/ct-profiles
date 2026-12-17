// Standalone ABI test for a locally built shared library. Uses synthetic data only.
#include <cstdint>
#include <cmath>
#include <stdexcept>
#include <iostream>
using I = std::int64_t;
using U = std::uint8_t;
struct Cell { const void* data; I ny, nx, type; };
extern "C" int ct_profiles_v2(const I*,const Cell*,const double*,const double*,const double*,
    const U*,float*,float*,U*,I*,I*) noexcept;
extern "C" int ct_surface(const I*,const double*,const double*,double*,double*) noexcept;
void require(bool ok,const char* why) { if(!ok) throw std::runtime_error(why); }

int main() {
    static_assert(sizeof(Cell)==32,"64-bit platforms only");
    // Interpolate the plane x = j, y = i, z = 2 at the centre of one pixel.
    const I shape[6]={8,8,1,1,1,1};
    const double scale[2]={1.,1.};
    double mesh[8*8*3],xyz[3],n[3];
    for(int i=0;i<8;i++)for(int j=0;j<8;j++){
        const int k=3*(i*8+j);
        mesh[k]=j; mesh[k+1]=i; mesh[k+2]=2.;
    }
    require(!ct_surface(shape,scale,mesh,xyz,n),"surface call");
    require(xyz[0]==1.5 && xyz[1]==1.5 && xyz[2]==2. && n[0]==0 && n[1]==0 && n[2]==1,"plane");

    // Four cubes stacked along Z, each 4 cubed. One real zero, two absent blocks.
    U data[4][64]={};
    for(int z=0;z<16;++z) for(int y=0;y<4;++y) for(int x=0;x<4;++x)
        data[z/4][(z%4)*16+y*4+x]=U(z*8+y*2+x);
    Cell blocks[4]={{data[0],4,4,1},{},{},{data[3],4,4,1}};
    const I meta[]={16,4,4,4,4,4,0,0,0,4,1,1,6,2,4,0};
    const double p[]={0,0,0, xyz[0],xyz[1],xyz[2], 1,1,3.5, 1,1,7.5, 1,1,15, 1,1,2};
    const double norm[]={0,0,1, n[0],n[1],n[2], 0,0,1, 0,0,1, 0,0,1, 0,0,1};
    const double offsets[]={0.,1.};
    const U good[]={1,1,1,1,1,0};
    for(int pass=0;pass<2;pass++){
        if(pass)for(int j=1;j<=2;j++)blocks[j]={data[j],4,4,1};
        float ct[12],support[12]={};
        U reason[12]={};
        I stats[12]={},pairs[12];
        for(auto& c:ct)c=NAN;
        for(auto& code:pairs)code=-1;
        require(!ct_profiles_v2(meta,blocks,p,norm,offsets,good,ct,support,reason,stats,pairs),"sample call");
        require(!reason[0] && ct[0]==0 && support[0]==1,"stored zero");
        require(ct[1]==20.5 && ct[7]==28.5 && !reason[7],"trilinear");
        require(reason[10]==2 && reason[5]==1 && reason[11]==1,"volume and geometry");
        for(int i=0;i<12;++i)require(bool(reason[i])==std::isnan(ct[i]),"invalid samples");
        if(!pass) {
            require(reason[2]==4 && support[2]==.5 && !support[3],"partial support");
            require(stats[3]==3 && stats[4]==2 && stats[5]==1,"block 1");
            require(stats[6]==2 && stats[7]==1 && stats[8]==0,"block 2");
            require(pairs[6]==1 && pairs[7]==2,"joint dependencies");
        } else {
            require(ct[2]==31 && ct[3]==63 && ct[8]==39 && ct[9]==71,"restoration");
            for(auto v:stats)require(v==0,"restoration counts");
        }
    }
    std::cout<<"PASS shared library, geometry, interpolation, stored zero, gaps, pair, restoration\n";
}
