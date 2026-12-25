#include <math.h>
#include <assert.h>
#include "q.c"

typedef struct {X id[14],mag[12][32];} Prob;
static void reset_probs(Prob *p){
    X *x=(X*)p;
    for(size_t j=0;j<sizeof(Prob)/sizeof(X);j++){x[j].p=32768;x[j].n=0;}
}
static inline int context(int f,int last,int parity){
    return (last?4+4*parity:0)+f;
}
size_t packcells(int dim,int nv,const int *words,int num,int nbits,const int16_t *values,const int16_t *labels,u8 *buf){
    Prob p;reset_probs(&p);E e={0,0xFFFFFFFFu,0,1,buf,0};
    for(int j=0;j<nv;j++){
        int code=labels[j],h=code/num,w=words[code%num],parity=h;
        for(int i=0;i<nbits;i++)ebx(&e,&p.id[i],(code>>i)&1);
        for(int k=0;k<dim;k++){
            int f=h+2*((w>>k)&1),last=k==dim-1,ctx=context(f,last,parity);
            int v=values[j*dim+k];
            if(last){assert((v&1)==parity);v=(v-parity)/2;}else parity^=v&1;
            int s=v<0?-2*v-1:2*v;
            eux(&e,p.mag[ctx],s);
        }
    }
    for(int i=0;i<5;i++)sl(&e);
    return e.n;
}
void unpackcells(int dim,int nv,const int *words,int num,int nbits,int16_t *values,int16_t *labels,const u8 *buf,int bytes){
    Prob p;reset_probs(&p);D d={0xFFFFFFFFu,0,buf+1,buf+bytes};
    for(int k=0;k<4;k++)d.code=(d.code<<8)|*d.p++;
    for(int j=0;j<nv;j++){
        int code=0;
        for(int i=0;i<nbits;i++)code|=dbx(&d,&p.id[i])<<i;
        labels[j]=code;
        int h=code/num,w=words[code%num],parity=h;
        for(int k=0;k<dim;k++){
            int f=h+2*((w>>k)&1),last=k==dim-1,ctx=context(f,last,parity);
            int s=dux(&d,p.mag[ctx]);
            int v=(s&1)?-(s+1)/2:s/2;
            if(last)v=2*v+parity;else parity^=v&1;
            values[j*dim+k]=v;
        }
    }
}

static int words24[4096],inv24[4096],words8[2]={0,255};
void init_codec(){
    for(int k=0;k<4096;k++){
        unsigned w=0;
        for(int i=0;i<12;i++) if(k&(1<<i))w^=0xae3u<<i;
        words24[k]=w|(__builtin_parity(w)<<23);
        inv24[w&4095]=k;
    }
}
size_t encode_matrix(const int16_t *p,int rows,int cols,int dim,u8 *buf){
    int nv=rows/dim*cols;
    int *ws=dim==24?words24:words8,m=dim==24?4096:2;
    int16_t *vals=malloc((size_t)nv*dim*2),*ids=malloc((size_t)nv*2);
    assert(vals&&ids);
    for(int j=0;j<nv;j++){
        long pos=(long)(j/cols)*dim*cols+j%cols;
        int h=p[pos]&1,w=0;
        for(int k=0;k<dim;k++){
            int raw=p[pos+k*cols];
            assert((raw&1)==h);
            w|=((raw>>1)&1)<<k;
            vals[j*dim+k]=raw>>2;
        }
        int code=dim==24?inv24[w&4095]:(w&1);
        assert(ws[code]==w && (dim==24||!h));
        ids[j]=code+h*m;
    }
    size_t n=packcells(dim,nv,ws,m,dim==24?13:1,vals,ids,buf);
    free(vals);free(ids);return n;
}
void decode_matrix(const u8 *buf,int n,int16_t *p,int rows,int cols,int dim){
    int nv=rows/dim*cols;
    int *ws=dim==24?words24:words8,m=dim==24?4096:2;
    int16_t *vals=malloc((size_t)nv*dim*2),*ids=malloc((size_t)nv*2);
    assert(vals&&ids);
    unpackcells(dim,nv,ws,m,dim==24?13:1,vals,ids,buf,n);
    for(int j=0;j<nv;j++){
        long pos=(long)(j/cols)*dim*cols+j%cols;
        int code=ids[j],w=ws[code%m],h=code/m;
        for(int k=0;k<dim;k++)p[pos+k*cols]=4*vals[j*dim+k]+2*((w>>k)&1)+h;
    }
    free(vals);free(ids);
}
