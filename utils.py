import os
from typing import List
import re
import json
import math
from fractions import Fraction

import hashlib
import copy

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

def read_jsonl(path: str) -> list[dict]:
    with open(path, "r") as f:
        return [json.loads(line) for line in f]

def write_jsonl(path: str, data: list[dict]):
    with open(path, "w") as f:
        for item in data:
            json.dump(item, f)
            f.write("\n")

def read_json(path: str) -> dict:
    with open(path, "r") as f:
        return json.load(f)

def write_json(path: str, data: dict):
    with open(path, "w") as f:
        json.dump(data, f, indent=4, ensure_ascii=False)
        
        
def _strip_math_delimiters(s: str) -> str:
    """去掉外层的 $, $$, \\( \\), \\[ \\] 这类数学环境包裹。"""
    s = s.strip()
    if s.startswith("$$") and s.endswith("$$"):
        return s[2:-2].strip()
    if s.startswith("$") and s.endswith("$") and len(s) >= 2:
        return s[1:-1].strip()
    if s.startswith(r"\[") and s.endswith(r"\]"):
        return s[2:-2].strip()
    if s.startswith(r"\(") and s.endswith(r"\)"):
        return s[2:-2].strip()
    return s

def _strip_outer_pair(s: str, left: str, right: str) -> str:
    """如果最外层刚好是一对完整的括号/花括号，就剥掉一层。"""
    s = s.strip()
    if not (s.startswith(left) and s.endswith(right)):
        return s
    depth = 0
    for i, ch in enumerate(s):
        if ch == left:
            depth += 1
        elif ch == right:
            depth -= 1
            # 在最后一个字符之前 depth 就回到 0，说明外层不是完整包裹
            if depth == 0 and i != len(s) - 1:
                return s
    # 能走到这里说明最外层是完整包裹
    if depth == 0:
        return s[1:-1].strip()
    return s

def _strip_outer_parens(s: str) -> str:
    return _strip_outer_pair(s, "(", ")")

def _strip_outer_braces(s: str) -> str:
    return _strip_outer_pair(s, "{", "}")

def _normalize_latex_core(ans: str | None) -> str | None:
    """LaTeX 轻度归一化（不做复杂语义，只做格式归一）。"""
    if ans is None:
        return None
    s = ans.strip()
    if not s:
        return ""
    s = _strip_math_delimiters(s)
    # 去掉 \boxed
    s = re.sub(r"\\boxed\s*", "", s)
    # 去掉 \left / \right
    s = re.sub(r"\\left|\\right", "", s)
    # \dfrac / \tfrac 统一成 \frac
    s = re.sub(r"\\[dt]?frac", r"\\frac", s)
    # \{ \} 规范成 { }
    s = s.replace(r"\{", "{").replace(r"\}", "}")
    # 合并 & 去掉空白
    s = re.sub(r"\s+", "", s)
    return s

def _split_top_level(s: str, sep: str = ",") -> list[str]:
    """在顶层逗号处分割（忽略括号/花括号/中括号内的逗号）。"""
    parts = []
    buf = []
    depth_paren = depth_brace = depth_bracket = 0
    for ch in s:
        if ch == "(":
            depth_paren += 1
        elif ch == ")":
            depth_paren -= 1
        elif ch == "{":
            depth_brace += 1
        elif ch == "}":
            depth_brace -= 1
        elif ch == "[":
            depth_bracket += 1
        elif ch == "]":
            depth_bracket -= 1

        if ch == sep and depth_paren == depth_brace == depth_bracket == 0:
            parts.append("".join(buf).strip())
            buf = []
        else:
            buf.append(ch)
    if buf:
        parts.append("".join(buf).strip())
    return [p for p in parts if p != ""]

_num_re = re.compile(r"^[+-]?\d+(?:\.\d+)?$")

def _parse_number_like(s: str):
    """
    尝试把字符串解析成数字：
    - 纯整数/小数:  "2", "2.0", "02"
    - 简单分数:    "1/2", "3/4"
    解析失败返回 None。
    """
    t = _strip_outer_braces(_strip_outer_parens(s.strip()))

    # 纯 float 形式
    if _num_re.match(t):
        try:
            return float(t)
        except Exception:
            return None

    # 简单 a/b 形式
    if "/" in t:
        num, den = t.split("/", 1)
        if (num.replace(".", "", 1).lstrip("+-").isdigit() and
                den.replace(".", "", 1).lstrip("+-").isdigit()):
            try:
                return float(Fraction(t))
            except Exception:
                pass
    return None

# ---------- 对外主函数：answers_match ----------

def answers_match(
    pred: str | None,
    ref: str | None,
    *,
    rel_tol: float = 1e-6,
    abs_tol: float = 1e-8,
    _depth: int = 0,
) -> bool:
    """
    判断两个数学答案 pred / ref 是否“等价”：
    - 返回 True 表示认为答案一致，否则 False。
    - 主要面向 LaTeX / 文本形式的数学答案比较。
    """
    if pred is None or ref is None:
        return False
    if _depth > 5:
        # 避免极端嵌套导致递归过深
        return False

    # 1) 基础 LaTeX 归一化
    p = _normalize_latex_core(pred)
    r = _normalize_latex_core(ref)
    if p is None or r is None:
        return False

    # 2) 归一化后直接字符串相等
    if p == r:
        return True

    # 3) 再试一层去掉最外层圆括号后的比较（针对 (3,pi/2) vs 3,pi/2 等情况）
    p1 = _strip_outer_parens(p)
    r1 = _strip_outer_parens(r)
    if p1 == r1:
        return True
    p, r = p1, r1

    # 4) 尝试数字比较（包括分数）
    pn = _parse_number_like(p)
    rn = _parse_number_like(r)
    if pn is not None and rn is not None:
        if math.isclose(pn, rn, rel_tol=rel_tol, abs_tol=abs_tol):
            return True

    # 5) 向量 / 坐标 / 多元答案：(a,b,...)，按逗号分隔递归比较
    ps = _split_top_level(p, ",")
    rs = _split_top_level(r, ",")
    if len(ps) > 1 and len(ps) == len(rs):
        return all(
            answers_match(pi, ri, rel_tol=rel_tol, abs_tol=abs_tol, _depth=_depth + 1)
            for pi, ri in zip(ps, rs)
        )

    # 6) 集合答案：{a,b} == {b,a}
    if p.startswith("{") and p.endswith("}") and r.startswith("{") and r.endswith("}"):
        p_items = _split_top_level(p[1:-1], ",")
        r_items = _split_top_level(r[1:-1], ",")
        if len(p_items) == len(r_items):
            used = [False] * len(r_items)
            for pi in p_items:
                found = False
                for j, ri in enumerate(r_items):
                    if not used[j] and answers_match(
                        pi, ri, rel_tol=rel_tol, abs_tol=abs_tol, _depth=_depth + 1
                    ):
                        used[j] = True
                        found = True
                        break
                if not found:
                    break
            else:
                return True

    # 7) 可选：符号等价（需要 sympy + latex parser）
    try:
        import sympy as sp
        from sympy.parsing.latex import parse_latex

        # 只在不是明显向量/多元的情况下尝试
        if len(ps) <= 1 and len(rs) <= 1:
            try:
                ep = parse_latex(p)
                er = parse_latex(r)
                if sp.simplify(ep - er) == 0:
                    return True
            except Exception:
                # 解析失败就当没这个能力，优雅降级
                pass
    except Exception:
        # 没装 sympy 或 parser，就直接跳过
        pass

    return False


def extract_boxed_answer(text: str) -> str | None:
    """
    从文本中抽取最后一个 \boxed{...} 里的内容。
    支持花括号嵌套，例如：
      \boxed{\sqrt{14.5}}
      \boxed{\frac{\sqrt{3}}{2}}
      \boxed{\frac{1}{1+\sqrt{2}}}
    若不存在 \boxed{...}，则回退为文本中最后一个数字。
    """
    # 找最后一个 \boxed 出现的位置（题目一般是最后一个才是最终答案）
    idx = text.rfind(r"\boxed")
    if idx == -1:
        # 没有 \boxed，回退到数字提取
        numbers = re.findall(r"-?\d+(?:\.\d+)?", text)
        return numbers[-1] if numbers else None

    # 找到 \boxed 后面的第一个 '{'
    start = text.find("{", idx)
    if start == -1:
        # 语法不完整，同样回退到数字
        numbers = re.findall(r"-?\d+(?:\.\d+)?", text)
        return numbers[-1] if numbers else None

    # 从这个 '{' 开始做括号配对
    depth = 0
    for i in range(start, len(text)):
        ch = text[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            # 当 depth 回到 0 时，说明找到了和 start 对应的那个 '}'，
            # 中间的内容就是 \boxed{ ... } 的“...”
            if depth == 0:
                content = text[start + 1 : i].strip()
                return content or None

    # 没配对成功，回退到数字提取
    numbers = re.findall(r"-?\d+(?:\.\d+)?", text)
    return numbers[-1] if numbers else None

def calculate_md5(text: str) -> str:
    md5_hash = hashlib.md5()
    md5_hash.update(text.encode("utf-8"))
    return md5_hash.hexdigest()

def prob_hit_correct(num_correct: int, num_total: int, k: int) -> float:
    """
    不放回抽样：从 num_total 个样本中抽 k 个，num_correct 个是正确样本。
    返回：抽到至少 1 个正确样本的概率。
    """
    C, N = int(num_correct), int(num_total)
    k = int(k)

    if N < 0 or C < 0 or k < 0:
        raise ValueError("num_correct, num_total, k 必须是非负整数")
    if C > N:
        raise ValueError("num_correct 不能大于 num_total")
    if k > N:
        raise ValueError("k 不能大于 num_total（不放回抽样）")

    if k == 0 or C == 0:
        return 0.0
    if N - C < k:
        # 错误样本不足以填满 k 个 => 必然至少抽到 1 个正确
        return 1.0

    # 用 lgamma 计算组合数的 log，避免 N 很大时溢出
    def logC(n: int, r: int) -> float:
        return math.lgamma(n + 1) - math.lgamma(r + 1) - math.lgamma(n - r + 1)

    log_p_miss = logC(N - C, k) - logC(N, k)  # 全抽到错误样本的概率的 log
    p_miss = math.exp(log_p_miss)
    return 1.0 - p_miss