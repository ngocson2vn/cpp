# GDB Tips

## Define a custom command
vim ~/.gdbinit
```Python
define ni
  nexti
  disassemble $pc-40,$pc+30
end
```

## Print value at a memory address
```
(gdb) x/xg 0x7fff6a47d00a 
0x7fff6a47d00a: 0xb46000007ffedc00
```
x: Hex format  
g: Giant words (eight bytes).

## List functions
```C++
info functions xxx
```

# Pretty print
https://github.com/Microsoft/vscode-cpptools/issues/1414
https://sourceware.org/gdb/wiki/STLSupport

sudo apt install subversion -y
cd /data00/home/son.nguyen/workspace/tools/python
svn co svn://gcc.gnu.org/svn/gcc/trunk/libstdc++-v3/python

# Print string at address
x/s 0x7fe1dc3686c0

# info symbol
```C++
info symbol 0x7fe1dd9f8120
tensorflow::internal::LogMessageFatal::~LogMessageFatal()@got.plt in section .got.plt of ./lib/libtensorflow_framework.so.2
```

# Find function address
```Bash
info address function_name
```

# Find line of code
Given a runtime backtrace:
```C++
frame #7: Worker::run() + 0xf65 (0x7f9da5d86ff1 in /path/to/libxxx.so)
```
To find the exact line of code, peform the following steps: <br/>
**Step 1: Load the .so file into GDB**
```Bash
gdb /path/to/libxxx.so
```
**Step 2: Issue info line command**
```Bash
(gdb) info line *('Worker::run' + 0xf65)
Line 697 of "/path/to/worker.cc"
   starts at address 0x1ebf74 <_Zxxx+3816>
   and ends at 0x1ec000 <_Zxxx+3956>.
```
Line 697 of "/path/to/worker.cc" was compiled into an instruction block (starts at address 0x1ebf74, and ends at 0x1ec000).

# Get core of a Python script
```Python
    cmd = [
        "/usr/bin/gdb",
        "-ex",
        "run",
        "-ex",
        "gcore worker.core",
        "--args",
        "python3",
        f"/path/to/worker.py",
        f"--model_name={model_name}",
        f"--model_meta_dir={model_meta_dir}",
        f"--metrics_prefix={metrics_prefix}",
        f"--profiler_config={os.getenv('PROFILER_CONFIG', '')}",
        f"--use_parallel={1 if use_parallel else 0}",
    ]
    stdout_file = open(stdout_filepath, "a")
    stderr_file = open(stderr_filepath, "a")
    process = subprocess.Popen(
        cmd,
        env=env,
        stdout=stdout_file,
        stderr=stderr_file,
        start_new_session=True,
    )
```

# Show disassembly flavor
```
show disassembly-flavor
```

# Load an object file
```bash
/usr/bin/gdb ./test_memcpy.o

(gdb) info functions
(gdb) disassemble convert_to_u32(float const&) 
Dump of assembler code for function _Z14convert_to_u32RKf:
   0x0000000000000000 <+0>:     mov    (%rdi),%eax
   0x0000000000000002 <+2>:     ret
End of assembler dump.
```