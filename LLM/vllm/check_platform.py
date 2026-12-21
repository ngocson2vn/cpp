from vllm.platforms import resolve_current_platform_cls_qualname

platform_cls_qualname = resolve_current_platform_cls_qualname()
print(f"platform_cls_qualname = {platform_cls_qualname}")

from vllm.platforms import current_platform
print(f"current_platform = {current_platform}")