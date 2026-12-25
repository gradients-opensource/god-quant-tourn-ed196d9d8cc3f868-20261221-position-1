// LLM projection weights. One CTA rounds a stripe of 24 output channels at one input.
// Input layout [stripes,24,cols], output = four times the reconstructed lattice values.
static __device__ __forceinline__ int golay_word(int k){
    unsigned int v=0;
    #pragma unroll
    for(int i=0;i<12;i++) if(k&(1<<i)) v^=0xae3u<<i;
    return v|((__popc(v)&1)<<23);
}
__device__ int word[4096];
extern "C" __global__ void make_words(){int t=blockIdx.x*blockDim.x+threadIdx.x;word[t]=golay_word(t);}
__device__ __forceinline__ void minloc(float &v,int &j){
    #pragma unroll
    for(int off=16;off;off/=2){
        float w=__shfl_down_sync(0xffffffff,v,off);
        int k=__shfl_down_sync(0xffffffff,j,off);
        if(w<v || (v==w && k<j)){v=w;j=k;}
    }
}
extern "C" __global__ void leech24(const float* __restrict__ w,short* __restrict__ out,int cols){
    constexpr int N=64;
    const int tid=threadIdx.x,lane=tid%32;
    long base=(long)(blockIdx.x/cols)*24*cols+blockIdx.x%cols;
    float x=lane<24?w[base+lane*cols]:0.f;
    __shared__ float2 tab[3][256];
    __shared__ int wi[8];
    __shared__ float ws[8];
    float best=1e30f;
    int token=0;
    #pragma unroll 1
    for(int h=0;h<2;h++){
        float v=x-0.25f*h;
        int q0=__float2int_rn(v),q1=__float2int_rn(v-.5f);
        float e0=v-q0,e1=v-.5f-q1;
        float s0=e0*e0,s1=e1*e1;
        float z0=1.f-2.f*fabsf(e0),z1=1.f-2.f*fabsf(e1);
        int parity0=__ballot_sync(0xffffffff,q0&1);
        int parity1=__ballot_sync(0xffffffff,q1&1);
        #pragma unroll
        for(int t=tid;t<768;t+=N){
            int b=t>>8,j=t&255;
            int parity=__popc(((((parity1^parity0)>>(b*8))&j)^(parity0>>(b*8)))&255)&1;
            float cost=0.f,extra=1.f;
            #pragma unroll
            for(int i=0;i<8;i++){
                int src=b*8+i;
                float ca=__shfl_sync(0xffffffff,s0,src),cb=__shfl_sync(0xffffffff,s1,src);
                float za=__shfl_sync(0xffffffff,z0,src),zb=__shfl_sync(0xffffffff,z1,src);
                bool use=(j>>i)&1;
                cost+=use?cb:ca;
                extra=fminf(extra,use?zb:za);
            }
            tab[b][j]=make_float2(cost,__int_as_float(__float_as_int(extra)|(parity<<31)));
        }
        __syncthreads();
        #pragma unroll 4
        for(int k=tid;k<4096;k+=N){
            int code=word[k];
            float2 a=tab[0][code&255],b=tab[1][(code>>8)&255],c=tab[2][code>>16];
            unsigned parity=(__float_as_uint(a.y)^__float_as_uint(b.y)^__float_as_uint(c.y))>>31;
            float extra=fminf(fminf(fabsf(a.y),fabsf(b.y)),fabsf(c.y));
            float cost=(a.x+b.x)+c.x+((parity^h)?extra:0.f);
            if(cost<best){best=cost;token=k+(h<<12);}
        }
        __syncthreads();
    }
    minloc(best,token);
    if(!lane){ws[tid>>5]=best;wi[tid>>5]=token;}
    __syncthreads();
    if(tid<32){
        float cost=lane<N/32?ws[lane]:1e30f;
        int id=lane<N/32?wi[lane]:0;
        minloc(cost,id);
        id=__shfl_sync(0xffffffff,id,0);
        int h=id>>12,mask=word[id&4095];
        int shift=2*((mask>>lane)&1)+h;
        float raw=x-.25f*shift;
        int q=__float2int_rn(raw);
        float e=raw-q;
        unsigned odd=(__popc(__ballot_sync(0xffffffff,(lane<24)&&(q&1)))&1)^h;
        float flip=lane<24?1.f-2.f*fabsf(e):2.f;
        int at=lane;
        minloc(flip,at);
        at=__shfl_sync(0xffffffff,at,0);
        if(odd && lane==at)q+=(e>=0?1:-1);
        if(lane<24)out[base+lane*cols]=(short)(4*q+shift);
    }
}
