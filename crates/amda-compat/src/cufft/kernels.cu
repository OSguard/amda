// SPDX-License-Identifier: Apache-2.0
// Compile once per precision with generate.sh. HOST runs one serial lane per block.
#ifdef HOST
#define ENTRY extern "C"
#define LOCAL
static thread_local unsigned block, lane, width;
#else
#define ENTRY extern "C" __attribute__((global))
#define LOCAL __attribute__((shared))
#define block __nvvm_read_ptx_sreg_ctaid_x()
#define lane __nvvm_read_ptx_sreg_tid_x()
#define width __nvvm_read_ptx_sreg_ntid_x()
#endif
using U = unsigned long long;
using T = REAL;
struct Z {
    T x,y;
    __attribute__((always_inline)) constexpr Z operator+(Z b) const {return {x+b.x,y+b.y};}
    __attribute__((always_inline)) constexpr Z operator-(Z b) const {return {x-b.x,y-b.y};}
    __attribute__((always_inline)) constexpr Z operator*(Z b) const {return {x*b.x-y*b.y,x*b.y+y*b.x};}
    __attribute__((always_inline)) constexpr Z conj() const {return {x,-y};}
};
#define ARGS const Z *src, Z *dst, const Z *roots, U n, U count, U mode, U a, U b, U c, U d, U e, U f
// Stockham stage: p frequencies have been resolved. Each butterfly
// reads at interval n/r and interleaves its outputs at interval p.
ENTRY void stock(ARGS) {
    LOCAL Z tile[2048];
    // Pack whole rows in LDS. All lanes, including those in a partial
    // last block, visit the same barriers.
    unsigned N=n;
    U start=U(block)*a;
    unsigned active=(count-start<a)?count-start:a;
    unsigned t=lane, threads=width;
    for(unsigned i=t;i<active;i+=threads) {
        Z x=src[start+i];
        tile[i]=mode?x.conj():x;
    }
    unsigned from=0;
    for(unsigned p=1;p<N;) {
#ifndef HOST
        __syncthreads();
#endif
        unsigned left=N/p;
        unsigned r=left%8==0?8:left%4==0?4:left%2==0?2:left%3==0?3:
                   left%5==0?5:left%7==0?7:left%11==0?11:13;
        unsigned to=1024-from;
        for(unsigned index=t;index<active/r;index+=threads) {
            unsigned i=index%(N/r), base=(index-i)*r;
            unsigned k=i%p, out=to+base+(i-k)*r+k;
            unsigned in=from+base+i;
            unsigned step=k*(left/r);
            Z x=tile[in];
            if(r==2 || r==4 || r==8) {
                unsigned h=N/r;
                Z y=tile[in+h]*roots[step];
                if(r==2) {
                    tile[out]=x+y; tile[out+p]=x-y;
                } else {
                    Z z=tile[in+2*h]*roots[2*step];
                    Z w=tile[in+3*h]*roots[3*step];
                    Z u=x+z,v=x-z,s=y+w,q=y-w;
                    if(r==8) {
                        Z j=tile[in+4*h]*roots[4*step];
                        Z l=tile[in+5*h]*roots[5*step];
                        Z m=tile[in+6*h]*roots[6*step];
                        Z o=tile[in+7*h]*roots[7*step];
                        // Two four-point transforms on even/odd indices.
                        u=(x+j)+(z+m); v=(x+j)-(z+m);
                        s=(y+l)+(w+o); q=(y+l)-(w+o);
                        Z g=x-j,h1=z-m,h2=y-l,h3=w-o;
                        Z rot={h1.y,-h1.x},rot2={h3.y,-h3.x};
                        Z odd1=(h2+rot2)*roots[N/8],odd3=(h2-rot2)*roots[3*N/8];
                        tile[out+p]=g+rot+odd1; tile[out+5*p]=g+rot-odd1;
                        tile[out+3*p]=g-rot+odd3; tile[out+7*p]=g-rot-odd3;
                        Z iq={q.y,-q.x};
                        tile[out]=u+s; tile[out+4*p]=u-s;
                        tile[out+2*p]=v+iq; tile[out+6*p]=v-iq;
                    } else {
                        Z iq={q.y,-q.x};
                        tile[out]=u+s; tile[out+2*p]=u-s;
                        tile[out+p]=v+iq; tile[out+3*p]=v-iq;
                    }
                }
            } else {
                for(unsigned j=0;j<r;j++) {
                    Z sum=x;
                    for(unsigned l=1;l<r;l++)
                        sum=sum+tile[in+l*(N/r)]*roots[(l*(step+j*(N/r)))%N];
                    tile[out+j*p]=sum;
                }
            }
        }
        from=to;
        p*=r;
    }
#ifndef HOST
    __syncthreads();
#endif
    for(unsigned i=t;i<active;i+=threads) {
        Z x=tile[from+i];
        dst[start+i]=mode?x.conj():x;
    }
}

// Modes 2/3 real recombination, 4 transpose,
// 5..7 Bluestein padding, spectral product and extraction.
ENTRY void map_fft(ARGS) {
    for(U i=U(block)*width+lane;i<count;i+=U(width)*f) {
        U row=i/n,k=i%n;
        if(mode<4) {
            U h=a/2;
            if(a%2) {
                dst[i]=k>h?src[row*b+a-k].conj():src[row*b+k];
            } else {
                Z x=src[row*b+k%b],y=src[row*b+(h-k)%b].conj();
                // A real inverse discards imaginary DC and Nyquist components.
                if(mode==3 && k==0) { x.y=0; y.y=0; }
                Z w=roots[k];
                Z v=(x-y)*(mode==2?Z{w.y,-w.x}:Z{w.y,w.x});
                Z z=x+y+v;
                dst[i]=mode==2?Z{z.x*T(0.5),z.y*T(0.5)}:z;
            }
        } else if(mode==4) {
            U j=k/b,l=k%b;
            Z x=src[i];
            if(c) {
                Z w=roots[j*l];
                x=x*(d?w.conj():w);
            }
            dst[row*n+l*a+j]=x;
        } else if(mode==5) {
            Z z={0,0};
            if(k<a) {
                Z x=src[row*a+k];
                z=(b?x.conj():x)*roots[k];
            }
            dst[i]=z;
        } else if(mode==6) {
            dst[i]=src[i]*roots[k];
        } else {
            Z z=src[row*a+k]*roots[k];
            dst[i]=b?z.conj():z;
        }
    }
}

// Coalesce both sides of full tiles. One extra column avoids LDS bank
// conflicts when reading columns. Ragged matrices use map_fft instead.
ENTRY void transpose_fft(ARGS) {
    LOCAL Z tile[16][17];
    unsigned columns=b, rows=a;
    unsigned tiles=columns/16;
    unsigned col=(block%tiles)*16, row=(block/tiles%(rows/16))*16;
    U base=U(block/(tiles*(rows/16)))*n;
    for(unsigned i=lane;i<256;i+=width) {
        unsigned y=i/16, x=i%16;
        Z z=src[base+(row+y)*columns+col+x];
        if(c) {
            Z w=roots[(row+y)*(col+x)];
            z=z*(d?w.conj():w);
        }
        tile[y][x]=z;
    }
#ifndef HOST
    __syncthreads();
#endif
    for(unsigned i=lane;i<256;i+=width) {
        unsigned y=i/16, x=i%16;
        dst[base+(col+y)*rows+row+x]=tile[x][y];
    }
}

// Bit 0 selects scatter, bit 1 a real endpoint and bit 2 real pairs.
ENTRY void layout_fft(ARGS) {
    U i=U(block)*width+lane;
    if(i>=count) return;
    U row=i/n,k=i%n;
    U off=row/(a*b)*c+(row/b%a)*d+(row%b)*e;
    if(mode&2) {
        U j=off+k*f*((mode&4)?2:1);
        if(mode&1) {
            ((T*)dst)[j]=src[i].x;
            if(mode&4) ((T*)dst)[j+f]=src[i].y;
        } else {
            dst[i]={((const T*)src)[j],(mode&4)?((const T*)src)[j+f]:T(0)};
        }
    } else {
        if(mode&1) dst[off+k*f]=src[i];
        else dst[i]=src[off+k*f];
    }
}
#ifdef HOST
ENTRY void simulate(unsigned op,U *v,unsigned grid) {
    width=1;
    lane=0;
    if(op==2) width=128;
    for(block=0;block<grid;block++)
        for(lane=0;lane<width;lane++)
            (op==0?stock:op==1?map_fft:op==2?layout_fft:transpose_fft)((Z*)v[0],(Z*)v[1],(Z*)v[2],v[3],v[4],v[5],v[6],v[7],v[8],v[9],v[10],v[11]);
}
#endif
