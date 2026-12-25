from triton.compiler import compile, ASTSource
from triton.backends.compiler import GPUTarget
from quantkit import distill_triton as h
for width,cap in [(64320,0.),(256000,30.)]:
    tiles=(width+1023)//1024
    for bits in (2, 3):
        args=dict(bits=bits,width=width,block=1024,scale=1.,cap=cap,tiles=tiles)
        for k,ptrs in [(h._statistics,'bf16 bf16 fp32'),(h._finish,'bf16 bf16 fp32 i64 fp32 fp32 fp32 fp32 fp32'),(h._gradient,'bf16 bf16 i64 fp32 fp32 fp32 fp32 fp32 bf16'),(h._skew_tiles,'bf16 bf16 fp32 fp32 fp32'),(h._skew_sum,'fp32 fp32 fp32')]:
            if bits == 2 and k in (h._skew_tiles,h._skew_sum):continue
            opts={n:args[n] for n in k.arg_names if n in args}
            if k in (h._finish,h._skew_sum):opts['block']=1<<(tiles-1).bit_length()
            ast=ASTSource(fn=k,signature=dict(zip(k.arg_names,['*'+t for t in ptrs.split()]+['constexpr']*len(opts))),constexprs=opts)
            obj=compile(ast,target=GPUTarget('cuda',90,32))
            print('compiled',bits,k.__name__,width,len(obj.asm['cubin']))
