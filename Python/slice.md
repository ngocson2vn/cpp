A slice is a way to take a section of a sequence (list, string, tuple and so on) by giving a start, a stop and an optional step: `seq[start:stop:step]`.

```python
a = [10, 20, 30, 40, 50]

a[1:4]    # [20, 30, 40]   start included, stop excluded
a[:2]     # [10, 20]       start defaults to the beginning
a[-2:]    # [40, 50]       negative indices count from the end
a[::2]    # [10, 30, 50]   every 2nd element
a[::-1]   # [50, 40, 30, 20, 10]   reversed
```

**`slice` is also a built-in type.** The colon syntax is shorthand: Python builds a `slice` object and passes it to the object's `__getitem__` method. These are equivalent:

```python
a[1:4]
a[slice(1, 4)]
a.__getitem__(slice(1, 4, None))
```

This lets you name and reuse a slice, or support slicing in your own class:

```python
first_three = slice(3)      # same as [:3]
a[first_three]              # [10, 20, 30]

class Seq:
    def __getitem__(self, key):
        if isinstance(key, slice):
            return key.indices(5)   # resolves None and negatives for length 5
        return key

Seq()[1:]    # (1, 5, 1)
```

With a comma, as in `x[:, 1:3]`, Python passes a tuple: `(slice(None), slice(1, 3))`. Built-in lists reject that, but NumPy and PyTorch use it for multi-dimensional indexing.

**Behaviours to remember**
- **Out-of-range slices don't raise an error:** `a[2:100]` returns `[30, 40, 50]`, while `a[100]` raises `IndexError`.
- **Slicing a list makes a shallow copy:** changing an element of `a[1:4]` leaves `a` alone. A NumPy or PyTorch slice is a *view* that shares memory, so writing to it changes the original.
- **You can assign to or delete a list slice:** `a[1:3] = [99]` replaces two elements with one, and `del a[1:3]` removes them.
- **PyTorch doesn't support negative steps:** `t[::-1]` raises an error, so use `torch.flip` instead.

**Special cases:** <br/>
```python
>>> slice(None)
slice(None, None, None)

>>> [slice(None)]
[slice(None, None, None)]

>>> [slice(None)] * 2
[slice(None, None, None), slice(None, None, None)]
```
