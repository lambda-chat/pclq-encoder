// Only compiled into the test oracle. Use upstream archive primitives unchanged.
#include "vendor/kumiko/csrc/pclq_rt_transcode_cpu.cpp"
extern "C" void planes(const uint8_t* pkt,const uint32_t* mask,const uint32_t* frozen,uint32_t* out){
    int pos=8;
    for(int i=0;i<1024;i++){
        int n=popcnt32(mask[i]);
        out[i]=expand_info_bits(read_bits_lsb_u8(pkt,pos,n),mask[i],frozen[i]);
        pos+=n;
    }
    polar_16384_cpu(out);
    polar_16384_cpu(out+512);
}
extern "C" void stream(const uint8_t* pkt,int s,int count,const int32_t* spec,
    const uint32_t* fast,const uint32_t* fc,const uint16_t* fi,const uint16_t* cl,
    const uint16_t* ss,int ml,int8_t* out){
    StreamSpec sp;
    static_assert(sizeof(sp)==44);
    memcpy(&sp,spec,sizeof(sp));
    int d=pkt[0];
    unpack_stream_archive(pkt,s?65535:15605,s?-1:1,15605,65536,count,sp,
        fast+d*FAST_SIZE,fc+d*MAX_CANON_STRIDE,fi+d*MAX_CANON_STRIDE,
        cl+d*MAX_CANON_STRIDE,ss+d*sp.tbl_stride,ml,out);
}
