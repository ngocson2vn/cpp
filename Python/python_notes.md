# Python Source Code
```Bash
ls -l ~/.pyenv/sources/3.11.2/Python-3.11.2
```

# Debug Frame
```C++
-exec p PyUnicode_AsUTF8(frame.f_code.co_filename)
-exec p PyUnicode_AsUTF8(frame.f_code.co_name)
```

# TYPE_CHECKING
In Python, `typing.TYPE_CHECKING` is only `True` when a static type checker (such as mypy, pyright, or an IDE's type analyzer) is analyzing your code. At runtime, when the Python interpreter executes your program, `TYPE_CHECKING` is always hardcoded to `False`.
