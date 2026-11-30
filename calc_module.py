"""
calc_module.py
--------------
A SAFE calculator for spoken maths ("what is 15 percent of 240", "12 times 7",
"square root of 144"). It never uses eval(): the expression is parsed into a
syntax tree and only numbers, + - * / ** % and sqrt/abs/round are allowed.
"""

import ast
import math
import operator
import re

OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
       ast.Div: operator.truediv, ast.Pow: operator.pow, ast.Mod: operator.mod,
       ast.FloorDiv: operator.floordiv}
FUNCS = {"sqrt": math.sqrt, "abs": abs, "round": round}

WORD_OPS = [(r"\bto the power of\b", "**"), (r"\bmultiplied by\b", "*"),
            (r"\btimes\b", "*"), (r"\bdivided by\b", "/"), (r"\bplus\b", "+"),
            (r"\bminus\b", "-"), (r"\bmodulo\b|\bmod\b", "%"),
            (r"\bsquared\b", "**2"), (r"\bcubed\b", "**3"), (r"\bx\b", "*")]
CUES = ("calculate", "what is", "whats", "how much is", "equals", "plus", "minus",
        "times", "multiplied", "divided", "percent", "per cent", "square root",
        "squared", "cubed", "power", "sqrt", "solve", "compute")


def _eval(node):
    if isinstance(node, ast.Expression):
        return _eval(node.body)
    if (isinstance(node, ast.Constant) and isinstance(node.value, (int, float))
            and not isinstance(node.value, bool)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in OPS:
        left, right = _eval(node.left), _eval(node.right)
        if isinstance(node.op, ast.Pow) and (abs(right) > 100 or abs(left) > 1e9):
            raise ValueError("That number is too big.")
        return OPS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        value = _eval(node.operand)
        return -value if isinstance(node.op, ast.USub) else value
    if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
            and node.func.id in FUNCS and len(node.args) == 1 and not node.keywords):
        return FUNCS[node.func.id](_eval(node.args[0]))
    raise ValueError("Unsupported expression.")


def safe_eval(expression):
    """Evaluate a maths expression safely. Raises ValueError / ZeroDivisionError."""
    return _eval(ast.parse(expression, mode="eval"))


def fmt(value):
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    if isinstance(value, float):
        return f"{value:,.6f}".rstrip("0").rstrip(".")
    return f"{value:,}"


def normalize_expression(text):
    t = text.lower().replace("what's", "whats").replace("\u00d7", "*").replace("\u00f7", "/")
    t = t.replace("^", "**")
    t = re.sub(r"(?<=\d),(?=\d{3}\b)", "", t)                       # 1,000 -> 1000
    t = re.sub(r"(\d+(?:\.\d+)?)\s*(?:%|percent|per cent)\s*of\s*(\d+(?:\.\d+)?)",
               r"(\1/100)*\2", t)
    t = re.sub(r"(?:square root|sqrt)\s*(?:of)?\s*(\d+(?:\.\d+)?)", r"sqrt(\1)", t)
    for pattern, symbol in WORD_OPS:
        t = re.sub(pattern, f" {symbol} ", t)
    t = t.replace("sqrt", "\u00a7")
    t = re.sub(r"[a-z]+", " ", t)                                   # drop other words
    t = re.sub(r"[^0-9+\-*/().%\u00a7\s]", " ", t).replace("\u00a7", "sqrt")
    return re.sub(r"\s+", " ", t).strip()


def extract_math(text):
    """Return {'expression','result'} or {'error'} if the text is a calculation."""
    expr = normalize_expression(text or "")
    if not expr or not re.search(r"\d", expr) or not re.search(r"[+\-*/%]|sqrt", expr):
        return None
    if re.search(r"\d{4}-\d{1,2}-\d{1,2}", expr):                  # a date, not maths
        return None
    lowered = text.lower().replace("what's", "whats")
    pure_math = re.fullmatch(r"[\d\s+\-*/().%^x\u00d7\u00f7]+", lowered.strip())
    if not (pure_math or any(cue in lowered for cue in CUES)):
        return None
    try:
        value = safe_eval(expr)
    except ZeroDivisionError:
        return {"expression": expr, "result": None, "error": "I can't divide by zero."}
    except (ValueError, SyntaxError, OverflowError, TypeError):
        return None
    return {"expression": expr, "result": fmt(value), "error": None}
