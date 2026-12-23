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
#ifdef HOST
#define DEVICE static inline
#else
#define DEVICE __attribute__((device, always_inline)) static inline
#endif
DEVICE void butterfly8(
    Z *tile, unsigned out, unsigned p, Z x, Z y, Z z, Z w, Z l, Z m, Z o, Z q) {
    Z u=(x+l)+(z+o),v=(x+l)-(z+o);
    Z s=(y+m)+(w+q),t=(y+m)-(w+q);
    Z g=x-l,r=z-o,j1=y-m,j3=w-q;
    Z rot={r.y,-r.x},rot2={j3.y,-j3.x},it={t.y,-t.x};
    constexpr T C=T(0.7071067811865475244);
    Z odd1=(j1+rot2)*Z{C,-C},odd3=(j1-rot2)*Z{-C,-C};
    tile[out]=u+s; tile[out+4*p]=u-s;
    tile[out+p]=g+rot+odd1; tile[out+5*p]=g+rot-odd1;
    tile[out+2*p]=v+it; tile[out+6*p]=v-it;
    tile[out+3*p]=g-rot+odd3; tile[out+7*p]=g-rot-odd3;
}

DEVICE void butterfly3(Z &x,Z &y,Z &z) {
    constexpr T S=T(0.866025403784438647);
    Z sum=y+z, diff=y-z;
    Z u=x-Z{sum.x*T(0.5),sum.y*T(0.5)},q={diff.y*S,-diff.x*S};
    x=x+sum; y=u+q; z=u-q;
}

// A radix-nine stage is two radix-three stages with the intermediate
// transpose in registers. W9, W9^2 and W9^4 are the only nontrivial twiddles.
DEVICE void butterfly9(Z *tile,unsigned out,unsigned p,Z x[9]) {
    constexpr Z w1={T(0.766044443118978035),T(-0.642787609686539326)};
    constexpr Z w2={T(0.173648177666930349),T(-0.984807753012208059)};
    constexpr Z w4={T(-0.939692620785908384),T(-0.342020143325668733)};
#pragma unroll
    for(unsigned i=0;i<3;i++) butterfly3(x[i],x[i+3],x[i+6]);
    x[4]=x[4]*w1; x[5]=x[5]*w2;
    x[7]=x[7]*w2; x[8]=x[8]*w4;
#pragma unroll
    for(unsigned i=0;i<3;i++) {
        butterfly3(x[3*i],x[3*i+1],x[3*i+2]);
#pragma unroll
        for(unsigned j=0;j<3;j++) tile[out+(i+3*j)*p]=x[3*i+j];
    }
}

// Combine conjugate pairs of coefficients for frequencies k and 7-k.
DEVICE void butterfly7(Z *tile,unsigned out,unsigned p,Z x[7]) {
    constexpr T cosine[]={T(0.623489801858733531),T(-0.222520933956314404),T(-0.900968867902419126)};
    constexpr T sine[]={T(0.781831482468029809),T(0.974927912181823607),T(0.433883739117558120)};
    Z sum[3],diff[3],dc=x[0];
#pragma unroll
    for(unsigned i=0;i<3;i++) {
        sum[i]=x[i+1]+x[6-i];
        diff[i]=x[i+1]-x[6-i];
        dc=dc+sum[i];
    }
    tile[out]=dc;
#pragma unroll
    for(unsigned k=1;k<=3;k++) {
        Z u=x[0],v={};
#pragma unroll
        for(unsigned i=0;i<3;i++) {
            unsigned j=k*(i+1)%7, index=(j>3?7-j:j)-1;
            T c=cosine[index],s=j>3?-sine[index]:sine[index];
            u=u+Z{sum[i].x*c,sum[i].y*c};
            v=v+Z{diff[i].y*s,-diff[i].x*s};
        }
        tile[out+k*p]=u+v;
        tile[out+(7-k)*p]=u-v;
    }
}

// Stockham stage: p frequencies have been resolved. Each butterfly
// reads at interval n/r and interleaves its outputs at interval p.
ENTRY void stock(ARGS) {
    constexpr unsigned capacity=32768/sizeof(Z);
    LOCAL Z tile[2*capacity];
    // Pack whole rows in LDS. All lanes, including those in a partial
    // last block, visit the same barriers.
    unsigned P=b, stride=c, N=n*P;
    const Z *twiddle=roots;
    if(mode>=4) roots+=n*stride;
    unsigned start=block*unsigned(a);
    unsigned offset=stride==1?start:(block/(stride/P))*unsigned(n)*stride+block%(stride/P)*P;
    unsigned scale=(mode&2)?2:1, pitch=d;
    unsigned active=(count-start<a)?count-start:a;
    unsigned t=lane, threads=width;
    unsigned firstRow=block*unsigned((a*f)>>24);
    unsigned columnMul=unsigned(f)*unsigned(n);
    // Fuse the boundary butterflies when no recombination or
    // transpose is needed on that side. A one-stage transform must
    // still stage its input before writing a possibly aliased output.
    unsigned first=e&15;
    bool directIn=mode!=3 && first>=3 && first<=9 && n>first;
    if(!directIn) for(unsigned i=t;i<active;i+=threads) {
        Z x;
        if(mode==3) {
            unsigned local=(i*f)>>24, k=i-local*unsigned(n), row=firstRow+local;
            if(k>n-k) continue;
            Z u=src[row*(n+1)+k], v=src[row*(n+1)+n-k].conj();
            if(!k) { u.y=0; v.y=0; }
            Z w=roots[k];
            Z diff=(u-v)*Z{w.y,w.x};
            x=u+v+diff;
            // The input of the inverse is conjugated before Stockham.
            if(k && k<n-k) tile[i-k+n-k]=u+v-diff;
        } else if(mode==2) {
            unsigned local=(i*f)>>24;
            x=src[(firstRow+local)*pitch+i-local*unsigned(n)];
        } else {
            unsigned line=(U(i)*columnMul)>>24;
            x=src[stride==1?start+i:offset+line*(stride-P)+i];
        }
        tile[i]=(mode&1)?x.conj():x;
    }
    // f = ceil(2^24/N). For any divisor d of N, multiplying by
    // f*(N/d) and shifting gives exact division of indices < 4096:
    // the error is < index*N/(d*2^24) < 1/d.
    unsigned from=0, left=n;
    for(unsigned p=P;p<N;) {
#ifndef HOST
        if(p!=P || !directIn) __syncthreads();
#endif
        unsigned r=e&15;
        e>>=4;
        // A 16-bit reciprocal suffices for r <= 13, even at full capacity.
        unsigned invR=65535/r+1;
        unsigned to=capacity-from, h=(N*invR)>>16;
        unsigned rowMul=unsigned(f)*r, stageMul=unsigned(f)*left;
        left=(left*invR)>>16;
        bool load=p==P && directIn;
        bool store=left==1 && r>=3 && r<=5 && (mode<2 || mode==3);
        unsigned delta=stride==1?h:((unsigned(n)*invR)>>16)*stride;
        for(unsigned index=t;index<((active*invR)>>16);index+=threads) {
            unsigned row=(U(index)*rowMul)>>24, i=index-row*h, base=row*N;
            unsigned k=i-unsigned((U(i)*stageMul)>>24)*p, out=to+base+(i-k)*r+k;
            unsigned in=from+base+i;
            unsigned step=(stride==1?k:unsigned((U(k)*columnMul)>>24))*left*scale;
            if(r>=3 && r<=5) {
                Z x,y,z,w={},v={};
                if(load) {
                    unsigned line=(U(i)*columnMul)>>24;
                    unsigned pos=stride!=1?offset+line*(stride-P)+i:
                        (mode==2?(firstRow+row)*pitch:start+base)+i;
                    if(r==5) {
                        x=src[pos]; y=src[pos+delta]; z=src[pos+2*delta];
                        w=src[pos+3*delta]; v=src[pos+4*delta];
                        asm volatile("" ::: "memory");
                    } else {
                        x=src[pos]; y=src[pos+delta]; z=src[pos+2*delta];
                        if(r==4) w=src[pos+3*delta];
                    }
                    if(mode&1) {
                        x=x.conj(); y=y.conj(); z=z.conj(); w=w.conj(); v=v.conj();
                    }
                } else if(r==5) {
                    // Two independent loads. Each derived coefficient
                    // needs just one complex multiplication.
                    Z a1=roots[step],a2=roots[2*step],a3=a1*a2,a4=a2*a2;
                    x=tile[in]; y=tile[in+h]*a1; z=tile[in+2*h]*a2;
                    w=tile[in+3*h]*a3; v=tile[in+4*h]*a4;
                } else {
                    x=tile[in]; y=tile[in+h]*roots[step]; z=tile[in+2*h]*roots[2*step];
                    if(r==4) w=tile[in+3*h]*roots[3*step];
                }
                Z t0,t1,t2,t3={},t4={};
                if(r==3) {
                    butterfly3(x,y,z);
                    t0=x; t1=y; t2=z;
                } else if(r==4) {
                    Z q=y-w,iq={q.y,-q.x};
                    t0=(x+z)+(y+w); t2=(x+z)-(y+w);
                    t1=x-z+iq; t3=x-z-iq;
                } else {
                    Z a1=y+v,a2=z+w,b1=y-v,b2=z-w;
                    constexpr T C=T(0.309016994374947424), D=T(-0.809016994374947424);
                    constexpr T S=T(0.951056516295153572), R=T(0.587785252292473129);
                    Z u1=x+Z{C*a1.x+D*a2.x,C*a1.y+D*a2.y};
                    Z u2=x+Z{D*a1.x+C*a2.x,D*a1.y+C*a2.y};
                    Z v1={S*b1.y+R*b2.y,-S*b1.x-R*b2.x};
                    Z v2={R*b1.y-S*b2.y,-R*b1.x+S*b2.x};
                    t0=x+a1+a2; t1=u1+v1; t4=u1-v1; t2=u2+v2; t3=u2-v2;
                }
                if(store) {
                    unsigned line=(U(i)*columnMul)>>24;
                    unsigned pos=stride!=1?offset+line*(stride-P)+i:
                        (mode==3?(firstRow+row)*pitch:start+base)+i;
                    dst[pos]=mode?t0.conj():t0;
                    dst[pos+delta]=mode?t1.conj():t1;
                    dst[pos+2*delta]=mode?t2.conj():t2;
                    if(r>=4) dst[pos+3*delta]=mode?t3.conj():t3;
                    if(r==5) dst[pos+4*delta]=mode?t4.conj():t4;
                    asm volatile("" ::: "memory");
                } else {
                    tile[out]=t0; tile[out+p]=t1; tile[out+2*p]=t2;
                    if(r>=4) tile[out+3*p]=t3;
                    if(r==5) tile[out+4*p]=t4;
                }
            } else if(r==2) {
                Z x=tile[in],y=tile[in+h]*roots[step];
                tile[out]=x+y; tile[out+p]=x-y;
            } else if(r>=7 && r<=9) {
                unsigned line=(U(i)*columnMul)>>24;
                unsigned pos=stride!=1?offset+line*(stride-P)+i:
                    (mode==2?(firstRow+row)*pitch:start+base)+i;
                Z values[9];
                if(load) {
#pragma unroll
                    for(unsigned j=0;j<9;j++) {
                        if(j<r) values[j]=src[pos+j*delta];
                    }
                    // Do not merge an LDS load with a global load into a
                    // generic pointer at the join of these two branches.
                    asm volatile("" ::: "memory");
                    if(mode&1) {
#pragma unroll
                        for(unsigned j=0;j<9;j++) {
                            if(j<r) values[j]=values[j].conj();
                        }
                    }
                } else {
                    values[0]=tile[in];
#pragma unroll
                    for(unsigned j=1;j<9;j++) {
                        if(j<r) values[j]=tile[in+j*h]*roots[j*step];
                    }
                }
                if(r==9) butterfly9(tile,out,p,values);
                else if(r==7) butterfly7(tile,out,p,values);
                else butterfly8(tile,out,p,values[0],values[1],values[2],values[3],
                                values[4],values[5],values[6],values[7]);
            } else {
                Z x=tile[in];
                for(unsigned j=0;j<r;j++) {
                    Z sum=x;
                    // delta < scale*n, so a single subtraction wraps the phase.
                    unsigned delta=step+j*(scale*((unsigned(n)*invR)>>16)),phase=delta;
                    for(unsigned l=1;l<r;l++) {
                        sum=sum+tile[in+l*h]*roots[phase];
                        phase+=delta;
                        if(phase>=scale*n) phase-=scale*unsigned(n);
                    }
                    tile[out+j*p]=sum;
                }
            }
        }
        if(store) return;
        from=to;
        p*=r;
    }
#ifndef HOST
    __syncthreads();
#endif
    for(unsigned i=t;i<active;i+=threads) {
        if(mode>=4) {
            unsigned k=(i*f*P)>>24, j=i-k*unsigned(n);
            Z x=tile[from+j*P+k]*twiddle[(block%(stride/P))*N+i];
            dst[start+i]=(mode&1)?x.conj():x;
            continue;
        }
        Z x=tile[from+i];
        if(mode==2) {
            unsigned local=(i*f)>>24, k=i-local*unsigned(n), row=firstRow+local;
            if(k>n-k) continue;
            Z y=tile[from+i-k+(k?n-k:0)].conj(),w=roots[k];
            Z diff=(x-y)*Z{w.y,-w.x},z=x+y+diff;
            dst[row*(n+1)+k]={z.x*T(0.5),z.y*T(0.5)};
            if(!k) dst[row*(n+1)+n]={x.x-x.y,0};
            else if(k<n-k) {
                Z other=x+y-diff;
                dst[row*(n+1)+n-k]={other.x*T(0.5),-other.y*T(0.5)};
            }
        } else if(mode==3) {
            unsigned local=(i*f)>>24;
            dst[(firstRow+local)*pitch+i-local*unsigned(n)]=x.conj();
        } else {
            unsigned line=(U(i)*columnMul)>>24;
            dst[stride==1?start+i:offset+line*(stride-P)+i]=mode?x.conj():x;
        }
    }
}

#ifdef HOST
#define SYNC()
#else
#define SYNC() __syncthreads()
#endif
// Keep a radix-four store for full lane utilisation. Use radix eight
// while there are at least two bits left afterwards and no radix-two
// tail would be needed (log2 of the remaining length is 5 or >= 7).
ENTRY void short_fft(ARGS) {
    LOCAL Z tile[4096];
    unsigned P=b, stride=c, span=a, size=n*P;
    unsigned start=block*span, active=count-start<span?count-start:span;
    unsigned base=stride==1?start:block/(stride/P)*unsigned(n)*stride+block%(stride/P)*P;
    unsigned from=0, p=P;
    for(unsigned bits=f;;) {
        bool first=p==P, last=bits==2;
        unsigned shift=(bits==5 || bits>=7)?3:2;
        unsigned to=2048-from, h=size>>shift;
        for(unsigned i=lane;i<(active>>shift);i+=width) {
            unsigned row=(i&~(h-1))<<shift, j=i&(h-1), k=j&(p-1);
            unsigned in=row+j, out=row+((j-k)<<shift)+k;
            unsigned step=(k>>e)<<(bits-shift);
            unsigned pos=base+(stride==1?in:(in>>e)*stride+(in&(P-1)));
            unsigned delta=stride==1?h:(h>>e)*stride;
            Z x,y,z,w,l={},m={},o={},q={};
            if(first) {
                x=src[pos]; y=src[pos+delta]; z=src[pos+2*delta]; w=src[pos+3*delta];
                if(shift==3) {
                    l=src[pos+4*delta]; m=src[pos+5*delta];
                    o=src[pos+6*delta]; q=src[pos+7*delta];
                }
                if(mode) {
                    x=x.conj(); y=y.conj(); z=z.conj(); w=w.conj();
                    l=l.conj(); m=m.conj(); o=o.conj(); q=q.conj();
                }
            } else {
                x=tile[from+in];
                y=tile[from+in+h]*roots[step];
                z=tile[from+in+2*h]*roots[2*step];
                w=tile[from+in+3*h]*roots[3*step];
                if(shift==3) {
                    l=tile[from+in+4*h]*roots[4*step];
                    m=tile[from+in+5*h]*roots[5*step];
                    o=tile[from+in+6*h]*roots[6*step];
                    q=tile[from+in+7*h]*roots[7*step];
                }
            }
            if(shift==3) {
                butterfly8(tile,to+out,p,x,y,z,w,l,m,o,q);
                continue;
            }
            Z t=y-w,it={t.y,-t.x};
            Z u=(x+z)+(y+w),v=x-z+it,r=(x+z)-(y+w),s=x-z-it;
            if(last) {
                // In the final stage in == out and h == p. Keep global
                // stores separate from LDS stores during PTX generation.
                dst[pos]=mode?u.conj():u;
                dst[pos+delta]=mode?v.conj():v;
                dst[pos+2*delta]=mode?r.conj():r;
                dst[pos+3*delta]=mode?s.conj():s;
                asm volatile("" ::: "memory");
            } else {
                tile[to+out]=u; tile[to+out+p]=v;
                tile[to+out+2*p]=r; tile[to+out+3*p]=s;
            }
        }
        if(last) break;
        SYNC();
        from=to;
        bits-=shift;
        p<<=shift;
    }
}

// One LDS buffer. A lane owns eight values across the read/write barrier.
// With P interleaved columns, the low log2(P) bits never participate in
// the transform. Larger batches can also pack independent dense rows.
// Arguments a..f are block span, column count, row stride, auxiliary
// length, log2(column count) and log2(N). Modes 0..5 match stock.
// For modes 6/7 and 10..15 the auxiliary length is the unpadded input
// length. For modes 8/9 it is the second axis of the plane.
// Tables for 10/11 and 12 start with the transposition factors, then
// the column roots and finally the input chirp or convolution spectrum.
// Modes 14/15 only need the column roots followed by the output chirp.
ENTRY void power_fft(ARGS) {
    LOCAL Z tile[4096];
    unsigned N=n, P=b, stride=c, span=a, size=N*P;
    unsigned start=block*span;
    unsigned active=count-start<span?count-start:span;
    unsigned base=stride==1?start:(block/(stride/P)*N*stride+block%(stride/P)*P);
    const Z *twiddle=roots;
    bool blue=mode==6 || mode==7, plane=mode==8 || mode==9;
    // Three-pass Bluestein. The middle pass leaves the data conjugated
    // through the transpose, so the last pass uses a forward butterfly.
    bool pad=mode==10 || mode==11, product=mode==12, extract=mode>=14;
    unsigned matrix=N*stride, col=base&(matrix-1), batch=base/matrix;
    if(pad || product) roots+=matrix;
    if(mode==4 || mode==5) roots+=N*stride;
    unsigned pitch=d, scale=(mode==2 || mode==3)?2:1;
    // C2R and padded columns need a separate gather. Otherwise the
    // first butterfly can read eight independent operands directly.
    bool gather=pad || mode==3;
    unsigned quarter=active/4;
    if(gather) for(unsigned i=lane;i<active;i+=width) {
        unsigned k=i&(N-1), row=(start+i)>>f;
        Z x={};
        if(pad) {
            unsigned j=col+(i>>e)*stride+(i&(P-1));
            if(j<pitch) {
                Z v=src[batch*pitch+j];
                x=((mode&1)?v.conj():v)*roots[N+j];
            }
        } else {
            if(k>N-k) continue;
            Z u=src[row*(N+1)+k], v=src[row*(N+1)+N-k].conj();
            if(!k) { u.y=0; v.y=0; }
            Z w=roots[k];
            Z diff=(u-v)*Z{w.y,w.x};
            x=(u+v+diff).conj();
            if(k && k<N-k) tile[i-k+N-k]=u+v-diff;
        }
        tile[i]=x;
    }
    else for(unsigned i=lane;i<active/8;i+=width) {
        unsigned h=size/8, row=(i&~(h-1))*8, j=i&(h-1), k=j&(P-1);
        unsigned in=row+j, out=row+(j-k)*8+k;
        Z x,y,z,w,l,m,o,q;
        unsigned pos=mode==2?((start+in)>>f)*pitch+(in&(N-1)):
            (stride==1?start+in:base+(in>>e)*stride+(in&(P-1)));
        unsigned delta=stride==1?h:(N>>3)*stride;
        if(blue) {
            // The input occupies at most the first half of each padded row.
            unsigned k=in&(N-1), row=(start+in)>>f;
            Z inputs[4];
#pragma unroll
            for(unsigned u=0;u<4;u++) {
                unsigned j=k+u*h;
                inputs[u]={};
                if(j<pitch) {
                    Z v=src[row*pitch+j];
                    inputs[u]=((mode&1)?v.conj():v)*roots[2*N+j];
                }
            }
            x=inputs[0]; y=inputs[1]; z=inputs[2]; w=inputs[3];
            l=m=o=q=Z{};
        } else {
            x=src[pos]; y=src[pos+delta]; z=src[pos+2*delta]; w=src[pos+3*delta];
            l=src[pos+4*delta]; m=src[pos+5*delta];
            o=src[pos+6*delta]; q=src[pos+7*delta];
            // Keep both components together across the conjugation branch.
            asm volatile("" ::: "memory");
            if((mode&1) && !extract) {
                x=x.conj(); y=y.conj(); z=z.conj(); w=w.conj();
                l=l.conj(); m=m.conj(); o=o.conj(); q=q.conj();
            }
        }
        butterfly8(tile,out,P,x,y,z,w,l,m,o,q);
    }
    SYNC();
    // A second forward transform of the conjugate implements the inverse.
    for(unsigned round=0;;round++) {
        unsigned p=P, remaining=N;
        if(!round && !gather) { p*=8; remaining>>=3; }
        for(;remaining>=8;p*=8,remaining>>=3) {
#ifdef HOST
            // Model simultaneous reads by all lanes before any writes.
            Z old[4096];
            for(unsigned i=0;i<active;i++) old[i]=tile[i];
#else
            Z *old=tile;
#endif
            unsigned h=size/8;
            // Exactly span/8 threads on device, including the last partial group.
#ifdef HOST
            for(unsigned i=0;i<span/8;i++) {
#else
            {
                unsigned i=lane;
#endif
                unsigned row=(i&~(h-1))*8, j=i&(h-1), k=j&(p-1);
                unsigned in=row+j, out=row+(j-k)*8+k;
                unsigned step=(k>>e)*(remaining>>3)*scale;
                Z x={},y={},z={},w={},l={},m={},o={},q={};
                if(i<active/8) {
                    x=old[in]; y=old[in+h]; z=old[in+2*h]; w=old[in+3*h];
                    l=old[in+4*h]; m=old[in+5*h]; o=old[in+6*h]; q=old[in+7*h];
                    if(p!=P) {
                        // Derive the odd powers from the adjacent even ones.
                        Z a1=roots[step],a2=roots[2*step],a4=roots[4*step],a6=roots[6*step];
                        y=y*a1; z=z*a2; w=w*(a1*a2);
                        l=l*a4; m=m*(a1*a4); o=o*a6; q=q*(a1*a6);
                    }
                }
                // For the last radix-eight stage p == h. Each lane
                // overwrites only the eight locations it just read.
                if(remaining!=8) SYNC();
                if(i<active/8) {
                    butterfly8(tile,out,p,x,y,z,w,l,m,o,q);
                }
            }
            SYNC();
        }
        // The last radix 2 or 4 has identical input and output addresses.
        if(p<size) {
            // Keep the original eight points per lane. All tail
            // butterflies are disjoint, including across loop iterations.
            for(unsigned i=lane;i<active/8;i+=width) {
                unsigned h=size/8, row=(i&~(h-1))*8, j=i&(h-1);
                if(remaining==2) {
#pragma unroll
                    for(unsigned l=0;l<4;l++) {
                        unsigned k=j+l*h, pos=row+k;
                        Z x=tile[pos],y=tile[pos+p]*roots[(k>>e)*scale];
                        tile[pos]=x+y; tile[pos+p]=x-y;
                    }
                } else {
#pragma unroll
                    for(unsigned l=0;l<2;l++) {
                        unsigned k=j+l*h, pos=row+k, step=(k>>e)*scale;
                        Z x=tile[pos],y=tile[pos+p]*roots[step];
                        Z z=tile[pos+2*p]*roots[2*step],w=tile[pos+3*p]*roots[3*step];
                        Z t=y-w,it={t.y,-t.x};
                        tile[pos]=(x+z)+(y+w); tile[pos+2*p]=(x+z)-(y+w);
                        tile[pos+p]=x-z+it; tile[pos+3*p]=x-z-it;
                    }
                }
            }
            SYNC();
        }
        if(round) break;
        if(plane) {
            // The first pass leaves whole rows in natural order.
            // Treat the row index as the transform axis in round two.
            roots+=N;
            P=N; e=f; N=pitch; size=N*P;
            continue;
        }
        if(!blue && !product) break;
        for(unsigned j=lane;j<quarter;j+=width) {
#pragma unroll
            for(unsigned l=0;l<4;l++) {
                unsigned i=j+l*quarter;
                unsigned bin=product?col+(i>>e)*stride+(i&(P-1)):i&(N-1);
                tile[i]=(tile[i]*roots[N+bin]).conj();
            }
        }
        SYNC();
    }
    if(mode==4 || mode==5 || pad || product) {
        unsigned offset=(block%(stride/P))*size;
        for(unsigned j=lane;j<quarter;j+=width) {
            Z values[4];
#pragma unroll
            for(unsigned l=0;l<4;l++) {
                unsigned i=j+l*quarter;
                Z x=tile[(i&(N-1))*P+(i>>f)]*twiddle[offset+i];
                values[l]=mode==5?x.conj():x;
            }
#pragma unroll
            for(unsigned l=0;l<4;l++) dst[start+j+l*quarter]=values[l];
        }
        return;
    }
    if(mode<2 || plane) {
        // Four independent LDS reads per iteration. A quarter tile is
        // always a whole number of rows of the column bundle.
        for(unsigned j=lane;j<quarter;j+=width) {
            unsigned pos=stride==1?start+j:base+(j>>e)*stride+(j&(P-1));
            unsigned delta=stride==1?quarter:(N>>2)*stride;
#pragma unroll
            for(unsigned l=0;l<4;l++) {
                Z x=tile[j+l*quarter];
                dst[pos+l*delta]=(mode&1)?x.conj():x;
            }
        }
        return;
    }
    for(unsigned i=lane;i<active;i+=width) {
        if(blue || extract) {
            unsigned k=extract?col+(i>>e)*stride+(i&(P-1)):i&(N-1);
            if(k<pitch) {
                Z x=tile[i].conj()*roots[(extract?N:2*N)+k];
                unsigned row=extract?batch:(start+i)>>f;
                dst[row*pitch+k]=(mode&1)?x.conj():x;
            }
            continue;
        }
        Z x=tile[i];
        if(mode==2) {
            unsigned k=i&(N-1), row=((start+i)>>f);
            if(k>N-k) continue;
            Z y=tile[(i-k)+((N-k)&(N-1))].conj(),w=roots[k];
            Z diff=(x-y)*Z{w.y,-w.x},z=x+y+diff;
            dst[row*(N+1)+k]={z.x*T(0.5),z.y*T(0.5)};
            if(!k) dst[row*(N+1)+N]={x.x-x.y,0};
            else if(k<N-k) {
                Z other=x+y-diff;
                dst[row*(N+1)+N-k]={other.x*T(0.5),-other.y*T(0.5)};
            }
        } else {
            dst[((start+i)>>f)*pitch+(i&(N-1))]=x.conj();
        }
    }
}

// Modes 2/3 real recombination, 4 transpose,
// 5..7 Bluestein padding, spectral product and extraction.
ENTRY void map_fft(ARGS) {
    // All dense intermediate buffers fit in signed 32-bit element offsets.
    unsigned i=block*width+lane;
    if(i<count) {
        unsigned row=i/unsigned(n),k=i%unsigned(n);
        if(mode<4) {
            unsigned h=unsigned(a)/2;
            if(a%2) {
                dst[i]=k>h?src[row*b+a-k].conj():src[row*b+k];
            } else {
                Z x=src[row*b+(k==b?0:k)],y=src[row*b+(h-k==b?0:h-k)].conj();
                // A real inverse discards imaginary DC and Nyquist components.
                if(mode==3 && k==0) { x.y=0; y.y=0; }
                Z w=roots[k];
                Z v=(x-y)*(mode==2?Z{w.y,-w.x}:Z{w.y,w.x});
                Z z=x+y+v;
                dst[i]=mode==2?Z{z.x*T(0.5),z.y*T(0.5)}:z;
            }
        } else if(mode==4) {
            unsigned j=k/unsigned(b),l=k%unsigned(b);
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
// conflicts when reading columns. Mask both edges of ragged matrices.
ENTRY void transpose_fft(ARGS) {
    LOCAL Z tile[16][17];
    unsigned columns=b, rows=a;
    unsigned tiles=(columns+15)/16, bands=(rows+15)/16;
    unsigned col=(block%tiles)*16, row=(block/tiles%bands)*16;
    U base=U(block/(tiles*bands))*n;
    for(unsigned i=lane;i<256;i+=width) {
        unsigned y=i/16, x=i%16;
        if(row+y>=rows || col+x>=columns) continue;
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
        if(row+x>=rows || col+y>=columns) continue;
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
    if(op==1 || op==2) width=128;
    for(block=0;block<grid;block++)
        for(lane=0;lane<width;lane++)
            (op==0?stock:op==1?map_fft:op==2?layout_fft:op==3?transpose_fft:op==4?power_fft:short_fft)((Z*)v[0],(Z*)v[1],(Z*)v[2],v[3],v[4],v[5],v[6],v[7],v[8],v[9],v[10],v[11]);
}
#endif
