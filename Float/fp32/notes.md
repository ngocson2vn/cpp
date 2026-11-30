# convert_to_u32
```bash
/usr/bin/gdb ./test_memcpy.o
(gdb) info functions
All defined functions:

Non-debugging symbols:
0x0000000000000000  convert_to_u32(float const&)

(gdb) disassemble convert_to_u32(float const&) 
Dump of assembler code for function _Z14convert_to_u32RKf:
   0x0000000000000000 <+0>:     mov    (%rdi),%eax
   0x0000000000000002 <+2>:     ret
End of assembler dump.
```