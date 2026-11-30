#include <cstdint>
#include <cstring>

uint32_t convert_to_u32(float x) {
  uint32_t ret = 0;
  std::memcpy(&ret, &x, sizeof(ret));
  return ret;
}

/*
(gdb) disassemble convert_to_u32(float) 
Dump of assembler code for function _Z14convert_to_u32f:
   0x0000000000000000 <+0>:     movd   %xmm0,%eax
   0x0000000000000004 <+4>:     ret
End of assembler dump.
*/