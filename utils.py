import os
from typing import List


def list_files_by_suffix(root: str, format: str) -> List[str]:
    fmt = format.strip()
    if not fmt:
        raise ValueError("format must be non-empty")
    if not fmt.startswith("."):
        fmt = "." + fmt

    out: List[str] = []
    for dirpath, _, filenames in os.walk(root):
        for fn in filenames:
            if fn.endswith(fmt):
                out.append(os.path.abspath(os.path.join(dirpath, fn)))

    out.sort()
    return out
