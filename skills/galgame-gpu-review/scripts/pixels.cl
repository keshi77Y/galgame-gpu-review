// Every job compares A(x,y) to B(x+dx,y+dy) on the same fixed interior.
// 16 rows * 65535 columns * 1020 fits in uint. Host reduces partials in uint64.
#ifdef cl_amd_media_ops
#pragma OPENCL EXTENSION cl_amd_media_ops : enable
#define ACCUM(a,b,v) amd_sad((a),(b),(v))
#else
inline uint ACCUM(uint a, uint b, uint v) {
    uchar4 d = abs_diff(as_uchar4(a), as_uchar4(b));
    return v + (uint)d.x + d.y + d.z + d.w;
}
#endif

__attribute__((reqd_work_group_size(128,1,1)))
__kernel void compare(__global const uint *frames, __global const int4 *jobs,
                      __global uint *sums, int width, int height, int margin) {
    const int task = get_group_id(1), band = get_group_id(0);
    const int4 p = jobs[task];
    const int lane = get_local_id(0);
    const int y0 = margin + band * 16, y1 = min(y0 + 16, height - margin);
    const size_t stride = (size_t)width * height;
    __global const uint *a = frames + (size_t)p.x * stride;
    __global const uint *b = frames + (size_t)p.y * stride;
    uint sum = 0;
    for (int y = y0; y < y1; ++y) {
        int i = y * width + margin + lane;
        int j = (y + p.w) * width + margin + lane + p.z;
        for (int x = margin + lane; x < width - margin; x += 128, i += 128, j += 128)
            sum = ACCUM(a[i], b[j], sum);
    }
    __local uint tmp[128];
    tmp[lane] = sum;
    for (int s = 64; s; s >>= 1) {
        barrier(CLK_LOCAL_MEM_FENCE);
        if (lane < s) tmp[lane] += tmp[lane + s];
    }
    if (lane == 0) sums[task * get_num_groups(0) + band] = tmp[0];
}
