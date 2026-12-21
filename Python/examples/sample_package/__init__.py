def __getattr__(name: str):
  print(f"Executing {__package__}.__getattr__")
  if name == "current_platform":
    return "CUDA"
  raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__all__ = [
  "current_platform"
]
