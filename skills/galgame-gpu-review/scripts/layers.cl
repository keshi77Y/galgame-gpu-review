// Virtual canvas starts as an opaque base. Straight RGBA layers are processed in order.
// Output only the error statistics for each tile, never a copy of the source images.
__attribute__((reqd_work_group_size(128,1,1)))
__kernel void assemble(__global const uchar4 *assets, __global const int4 *scenes,
                       __global const int *layers, __global uint4 *result,
                       int width, int height) {
    const int k=get_global_id(1), i=get_global_id(0), lane=get_local_id(0);
    int4 scene=scenes[k]; // base offset, reference offset, layer start, layer count
    uint4 stats=(uint4)(0);
    if (i < width*height) {
        int x=i%width, y=i/width;
        uint4 out=convert_uint4(assets[scene.x+i]);
        for (int j=0; j<scene.w; j++) {
            __global const int *p=layers+6*(scene.z+j);
            int u=x-p[3], v=y-p[4];
            if (u<0 || v<0 || u>=p[1] || v>=p[2]) continue;
            uint4 src=convert_uint4(assets[p[0]+u+v*p[1]]);
            uint alpha=(src.w*(uint)p[5]+127u)/255u;
            out.xyz=(src.xyz*alpha+out.xyz*(255u-alpha)+127u)/255u;
        }
        uint4 d=abs_diff(out, convert_uint4(assets[scene.y+i]));
        uint peak=max(max(d.x,d.y), max(d.z,d.w));
        stats=(uint4)(d.x+d.y+d.z+d.w, peak!=0, peak, d.w!=0);
    }
    __local uint4 tmp[128];
    tmp[lane]=stats;
    for (int s=64; s; s>>=1) {
        barrier(CLK_LOCAL_MEM_FENCE);
        if (lane<s) {
            uint4 a=tmp[lane], b=tmp[lane+s];
            tmp[lane]=(uint4)(a.xy+b.xy,max(a.z,b.z),a.w+b.w);
        }
    }
    if (lane==0) result[k*get_num_groups(0)+get_group_id(0)]=tmp[0];
}
