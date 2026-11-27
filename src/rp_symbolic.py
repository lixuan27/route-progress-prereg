#!/usr/bin/env python3
"""RouteProgress S0: GSM-Symbolic references, per-instance milestones and structural-template tags.

Standalone (rp_cert.py did not exist when this was written): the reference extractor here is a
small self-contained one; the certificate package's Q/X/U definitions supersede the *approximate*
Q(x) and X(x) used for the V* column.

Inputs
  templates/NNNN.json   apple/ml-gsm-symbolic @ 3b645c25 templates/symbolic (question_annotated
                        with #init / #conditions / #answer, answer_annotated with <<e=v>>)
  gsm_symbolic_main.jsonl  HF apple/GSM-Symbolic main (100 templates x 50 instances; the instance
                        answers are the rendered answer_annotated with the <<...>> annotations
                        REMOVED, so milestones cannot be read from annotations directly)
  gsm8k_test.jsonl      original problems (annotations kept)
  gsm_symbolic_originals_prompts.jsonl  for the template prefix (X(x) approximation)

Per-instance milestones, route A ("template alignment"): answer_annotated is turned into a regex
(literal text, one capture group per {expr}, repeated {expr} as back-references, annotations
dropped). The group that directly follows an annotation `<<...>>` is that annotation's rendered
result. Route B ("explicit equations"): numbers that follow '=' in the instance answer. Final
milestones = route A when the alignment matches and every annotation result parses as a number,
else route B.

Structural tags (PLAN_v6 4.1), from the #answer expression:
  structural   the expression (after stripping int()/round()/float() wrappers, `$`, braces) is a
               single variable DISPLAYED in the question text, or a numeric constant
  hidden_single  it is a single variable that is NOT displayed (the unknown of a constraint)
  loose        structural, or the expression uses exactly one displayed numeric variable plus
               constants and + - * / // only
Empirical companions: share of instances whose gold answer is a number of the question.
"""
import argparse
import ast
import csv
import glob
import json
import os
import re
import statistics
import sys
from fractions import Fraction
from typing import Dict, List, Optional, Tuple

ANN = re.compile(r"<<[^<>]*>{1,2}")        # one template closes with a single '>'
ANN_EQ = re.compile(r"<<[^<>]*=([^<>=]+)>>")          # same rule as hp_g0a_analyze.milestones
NUM = re.compile(r"(?<![\w.])-?\$?\d[\d,]*(?:\.\d+)?(?:/\d+)?|(?<![\w.])\.\d+")
WORDNUM = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
    "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14,
    "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19, "twenty": 20,
    "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80,
    "ninety": 90, "hundred": 100, "thousand": 1000, "million": 1000000,
    "half": Fraction(1, 2), "twice": 2, "double": 2, "thrice": 3, "triple": 3, "dozen": 12,
    "quarter": Fraction(1, 4), "third": Fraction(1, 3), "once": 1, "a": None, "an": None,
}
WRAPPERS = {"int", "round", "float"}
CUR = re.compile(r"[$\u20ac\u00a3\u00a5\u20a3\u20b9]")   # $ EUR GBP JPY franc INR
NUMPAT = r"-?\d[\d,]*(?:\.\d+)?(?:/\d+)?"


def read_jsonl(path: str) -> List[dict]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def to_frac(s: str) -> Optional[Fraction]:
    s = CUR.sub("", s.strip()).replace(",", "").replace("%", "").strip().rstrip(".")
    if not s:
        return None
    try:
        if "/" in s:
            a, b = s.split("/", 1)
            return Fraction(a.strip()) / Fraction(b.strip())
        return Fraction(s)
    except (ValueError, ZeroDivisionError):
        return None


def canon(fr: Fraction) -> str:
    """Canonical text of an exact value: integer, finite decimal, else p/q."""
    if fr.denominator == 1:
        return str(fr.numerator)
    d = fr.denominator
    while d % 2 == 0:
        d //= 2
    while d % 5 == 0:
        d //= 5
    if d == 1:
        s = f"{float(fr):.10f}".rstrip("0")
        if Fraction(s) == fr:
            return s
    return f"{fr.numerator}/{fr.denominator}"


def dedup(xs: List[str]) -> List[str]:
    out = []
    for x in xs:
        if x not in out:
            out.append(x)
    return out


def numbers_in(text: str, words: bool = True) -> List[str]:
    """Approximate number set of a text: digit numbers, a/b fractions (value and both parts),
    N% (N and N/100), and a small word-number table. Canonical strings."""
    vals: List[Fraction] = []
    for m in NUM.finditer(text):
        tok = m.group(0)
        fr = to_frac(tok)
        if fr is not None:
            vals.append(fr)
        if "/" in tok:
            for part in tok.replace("$", "").split("/"):
                p = to_frac(part)
                if p is not None:
                    vals.append(p)
        if text[m.end():m.end() + 1] == "%" and fr is not None:
            vals.append(fr / 100)
    if words:
        for w in re.findall(r"[A-Za-z]+", text):
            v = WORDNUM.get(w.lower())
            if v is not None:
                vals.append(Fraction(v))
    return dedup([canon(v) for v in vals])


def gsm8k_milestones(answer: str) -> List[str]:
    """V(x) of a GSM8K reference: results of <<e=v>> annotations, deduplicated, in order."""
    out = []
    for m in ANN_EQ.finditer(answer):
        fr = to_frac(m.group(1))
        if fr is not None:
            out.append(canon(fr))
    return dedup(out)


def equation_results(working: str) -> List[str]:
    """Route B: numbers that directly follow '=' in the working (explicit equations)."""
    out = []
    for m in re.finditer(r"=\s*[$\u20ac\u00a3\u00a5\u20a3\u20b9]?\s*(" + NUMPAT + ")", working):
        fr = to_frac(m.group(1))
        if fr is not None:
            out.append(canon(fr))
    return dedup(out)


# ------------------------------------------------------------------------------------ templates

def split_braces(s: str) -> List[Tuple[str, str]]:
    """Tokenise into ('lit', text) and ('grp', expr) with balanced braces."""
    out, buf, i = [], [], 0
    while i < len(s):
        if s[i] == "{":
            depth, j = 1, i + 1
            while j < len(s) and depth:
                depth += s[j] == "{"
                depth -= s[j] == "}"
                j += 1
            assert depth == 0, "unbalanced brace"
            if buf:
                out.append(("lit", "".join(buf)))
                buf = []
            out.append(("grp", s[i + 1:j - 1]))
            i = j
        else:
            buf.append(s[i])
            i += 1
    if buf:
        out.append(("lit", "".join(buf)))
    return out


SENT = "\x00"


def lit_regex(text: str) -> str:
    parts = re.split(r"(\s+)", text)
    return "".join(r"\s+" if p.isspace() else re.escape(p) for p in parts if p)


def working_of(answer: str) -> str:
    return answer.rsplit("####", 1)[0].strip()


def build_alignment(answer_annotated: str, numeric_results: bool = True):
    """Regex for the rendered working and the list of group names that are annotation results."""
    work = working_of(answer_annotated)
    anns = ANN.findall(work)
    n_ann = len(anns)
    toks = split_braces(ANN.sub(SENT, work))
    names: Dict[str, str] = {}
    pattern, ms_groups, after_ann, missing = [], [], False, 0
    cur, n_occ = -1, 0
    occ: List[Tuple[str, str]] = []      # (annotation text, group name of its rendered result)
    for kind, val in toks:
        if kind == "lit":
            pieces = val.split(SENT)
            for pi, piece in enumerate(pieces):
                if pi > 0:
                    if after_ann:
                        missing += 1          # previous annotation had no group right after it
                    after_ann = True
                    cur += 1
                if piece:
                    if after_ann and piece.strip():
                        if not re.fullmatch(r"[\s$=]*", piece):
                            missing += 1
                            after_ann = False
                    pattern.append(lit_regex(piece))
        else:
            key = re.sub(r"\s+", "", val)
            if key in names:
                g = names[key]
                here = f"o{n_occ}"
                n_occ += 1
                pattern.append(f"(?P<{here}>(?P={g}))")
            else:
                g = f"g{len(names)}"
                names[key] = g
                # an annotation result is a number (greedy); other groups are lazy, one line
                pattern.append(f"(?P<{g}>{NUMPAT})" if after_ann and numeric_results
                               else f"(?P<{g}>[^\\n]+?)")
                here = g
            if after_ann:
                ms_groups.append(g)
                occ.append((anns[cur], here))
                after_ann = False
    if after_ann:
        missing += 1
    rx = re.compile(r"\s*" + "".join(pattern) + r"\s*", re.S)
    build_alignment.last_occ = occ
    build_alignment.last_names = dict(names)
    return rx, ms_groups, n_ann, missing, {v: k for k, v in names.items()}


def annotate_instance(work: str, m, occ, names: Dict[str, str], env: Dict[str, Fraction]):
    """Re-insert calculator annotations into a rendered instance working.

    For every template annotation whose rendered result was located, `<<lhs=v>>` is inserted just
    before the result, in the GSM8K format. lhs is the annotation's left side rendered from the
    captured groups (or, for sub-expressions that are not rendered anywhere, from the exact
    evaluation with the question's variable values; '?' when neither is available). Returns
    (annotated text, number of annotations whose lhs contains '?')."""
    inserts, unknown = [], 0
    for ann, g in occ:
        body = ann[2:].rstrip(">")
        depth, cut = 0, -1
        for i, ch in enumerate(body):
            depth += ch == "{"
            depth -= ch == "}"
            if ch == "=" and depth == 0:
                cut = i
        lhs_t = body[:cut] if cut >= 0 else body
        parts = []
        for kind, val in split_braces(lhs_t):
            if kind == "lit":
                parts.append(val)
                continue
            key = re.sub(r"\s+", "", val)
            if key in names:
                txt = CUR.sub("", m.group(names[key])).replace(",", "").strip()
            else:
                v = eval_expr(val, env)
                txt = canon(v) if v is not None else "?"
            parts.append(f"({txt})" if "/" in txt else txt)      # keep a/b fractions atomic
        lhs = re.sub(r"\s+", "", "".join(parts)).replace("\u00f7", "/").rstrip("=")
        unknown += "?" in lhs
        v_txt = CUR.sub("", m.group(g)).replace(",", "")
        inserts.append((m.start(g), f"<<{lhs}={v_txt}>>"))
    out = work
    for pos, text in sorted(inserts, reverse=True):
        out = out[:pos] + text + out[pos:]
    return out, unknown


def parse_template(d: dict) -> dict:
    qa = d["question_annotated"]
    head = re.split(r"\n\s*#\s*init", qa, 1)[0]
    displayed = {}
    for kind, val in split_braces(head):
        if kind == "grp" and "," in val:
            var, default = val.split(",", 1)
            displayed.setdefault(var.strip(), default.strip())
    init = re.search(r"#\s*init\s*:?(.*?)(?=\n\s*#\s*(?:conditions|answer)|\Z)", qa, re.S)
    numeric, allvars = set(), set()
    for line in (init.group(1) if init else "").splitlines():
        m = re.match(r"\s*-\s*([^=]+?)\s*=", line)
        if not m:
            continue
        for v in m.group(1).split(","):
            v = v.strip()
            if v.startswith("$"):
                numeric.add(v[1:])
            allvars.add(v.lstrip("$"))
    m = re.search(r"#\s*answer\s*[:=]\s*(.*)\Z", qa, re.S)
    expr_raw = m.group(1).strip() if m else ""
    expr = expr_raw.replace("$", "").strip()
    if expr.startswith("{") and expr.endswith("}"):
        expr = expr[1:-1].strip()
    return {"displayed": displayed, "numeric": numeric, "vars": allvars, "expr_raw": expr_raw,
            "expr": expr}


def unwrap(node: ast.AST) -> ast.AST:
    while (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
           and node.func.id in WRAPPERS and len(node.args) >= 1):
        node = node.args[0]
    return node


def tag_expression(expr: str, displayed: Dict[str, str], numeric: set) -> dict:
    try:
        tree = unwrap(ast.parse(expr, mode="eval").body)
    except SyntaxError:
        return {"structural": False, "hidden_single": False, "loose": False, "parse_ok": False,
                "n_vars": -1}
    funcs = {n.func.id for n in ast.walk(tree) if isinstance(n, ast.Call)
             and isinstance(n.func, ast.Name)}
    names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)} - funcs
    structural = (isinstance(tree, ast.Constant) and isinstance(tree.value, (int, float))) or (
        isinstance(tree, ast.Name) and tree.id in displayed)
    hidden_single = isinstance(tree, ast.Name) and tree.id not in displayed
    simple_ops = all(
        isinstance(n, (ast.BinOp, ast.UnaryOp, ast.Name, ast.Constant, ast.Load, ast.Add,
                       ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.USub, ast.Call))
        for n in ast.walk(tree)) and funcs <= WRAPPERS
    loose = structural or (len(names) == 1 and next(iter(names)) in displayed and simple_ops)
    return {"structural": bool(structural), "hidden_single": bool(hidden_single),
            "loose": bool(loose), "parse_ok": True, "n_vars": len(names)}


# ------------------------------------------------------- independent check of route A by evaluation

class Unbound(Exception):
    pass


def bind_question(d: dict, question: str, numeric: set) -> Dict[str, Fraction]:
    """Recover numeric variable values by aligning an instance question with question_annotated."""
    head = re.split(r"\n\s*#\s*init", d["question_annotated"], 1)[0].strip()
    names: Dict[str, str] = {}
    pattern = []
    for kind, val in split_braces(head):
        if kind == "lit":
            pattern.append(lit_regex(val))
            continue
        var = val.split(",", 1)[0].strip()
        if var in names:
            pattern.append(f"(?P={names[var]})")
        else:
            names[var] = f"q{len(names)}"
            pattern.append(f"(?P<{names[var]}>{NUMPAT}|[^\\n]+?)" if var in numeric
                           else f"(?P<{names[var]}>[^\\n]+?)")
    m = re.fullmatch(r"\s*" + "".join(pattern) + r"\s*", question, re.S)
    if m is None:
        return {}
    out = {}
    for var, g in names.items():
        if var not in numeric:
            continue
        raw = m.group(g).strip()
        fr = to_frac(raw) if re.fullmatch(NUMPAT, raw) else None
        if fr is None and WORDNUM.get(raw.lower()) is not None:
            fr = Fraction(WORDNUM[raw.lower()])
        if fr is not None:
            out[var] = fr
    return out


def safe_eval(node: ast.AST, env: Dict[str, Fraction]):
    """Exact evaluation of a template expression; raises Unbound for anything not arithmetic."""
    if isinstance(node, ast.Expression):
        return safe_eval(node.body, env)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) \
            and not isinstance(node.value, bool):
        return Fraction(str(node.value))
    if isinstance(node, ast.Name):
        if node.id not in env:
            raise Unbound(node.id)
        return env[node.id]
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        v = safe_eval(node.operand, env)
        return -v if isinstance(node.op, ast.USub) else v
    if isinstance(node, ast.BinOp):
        a, b = safe_eval(node.left, env), safe_eval(node.right, env)
        if isinstance(node.op, ast.Add):
            return a + b
        if isinstance(node.op, ast.Sub):
            return a - b
        if isinstance(node.op, ast.Mult):
            return a * b
        if isinstance(node.op, (ast.Div, ast.FloorDiv)) and b != 0:
            return a / b if isinstance(node.op, ast.Div) else Fraction(a // b)
        raise Unbound("op")
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
        args = [safe_eval(x, env) for x in node.args]
        if node.func.id == "int" and len(args) == 1:
            return Fraction(int(args[0]))
        if node.func.id == "float" and len(args) == 1:
            return args[0]
        if node.func.id == "Fraction" and len(args) in (1, 2) and (len(args) == 1 or args[1] != 0):
            return args[0] if len(args) == 1 else args[0] / args[1]
    raise Unbound(type(node).__name__)


def eval_expr(expr: str, env: Dict[str, Fraction]) -> Optional[Fraction]:
    try:
        return safe_eval(ast.parse(expr.strip(), mode="eval"), env)
    except (Unbound, SyntaxError, ZeroDivisionError, ValueError):
        return None


# ----------------------------------------------------------------------------------------- main

def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--templates", required=True)
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    test = read_jsonl(os.path.join(args.data, "gsm8k_test.jsonl"))
    sym = read_jsonl(os.path.join(args.data, "gsm_symbolic_main.jsonl"))
    origs = {r["template_id"]: r for r in
             read_jsonl(os.path.join(args.prompts, "gsm_symbolic_originals_prompts.jsonl"))}
    tmpl = {}
    for f in sorted(glob.glob(os.path.join(args.templates, "[0-9]*.json"))):
        d = json.load(open(f, encoding="utf-8"))
        tmpl[int(d["id_shuffled"])] = d
    assert sorted(tmpl) == list(range(100))
    by_t: Dict[int, List[dict]] = {}
    for r in sym:
        by_t.setdefault(int(r["id"]), []).append(r)

    try:                                       # optional cross-check with the certificate module
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import rp_cert
        cert_info = {"version": rp_cert.CERT_VERSION,
                     "sha256": __import__("hashlib").sha256(
                         open(rp_cert.__file__, "rb").read()).hexdigest()}
    except Exception as e:                     # noqa: BLE001 - rp_cert is another package's file
        rp_cert, cert_info = None, {"error": repr(e)}
    ms_rows, tag_rows = [], []
    stats = {"instances": 0, "route_A": 0, "route_B": 0, "A_equals_B": 0, "A_subset_B": 0,
             "align_fail": 0, "A_unparsed": 0, "instances_with_annotations": 0,
             "templates_with_missing_result_group": [], "templates_align_fail": {},
             "orig_vs_template_annotation_count_differs": [], "align_generic_fallback": 0,
             "annotations_inserted": 0, "annotations_lhs_unknown": 0,
             "cert": cert_info, "cert_V_equal": 0, "cert_V_subset": 0, "cert_errors": 0,
             "question_bound": 0, "check_agree": 0, "check_disagree": 0, "check_skipped": 0}
    chk_bad: Dict[int, int] = {}
    for t in range(100):
        d, inst = tmpl[t], by_t[t]
        o = int(d["id_orig"])
        assert all(int(r["original_id"]) == o for r in inst) and len(inst) == 50
        assert d["question"] == test[o]["question"] and d["answer"] == test[o]["answer"]
        info = parse_template(d)
        tags = tag_expression(info["expr"], info["displayed"], info["numeric"])
        rx_gen, ms_groups_gen, _, _, _ = build_alignment(d["answer_annotated"], False)
        occ_gen, names_gen = build_alignment.last_occ, build_alignment.last_names
        rx, ms_groups, n_ann, missing, g2expr = build_alignment(d["answer_annotated"])
        occ_num, names_num = build_alignment.last_occ, build_alignment.last_names
        if missing:
            stats["templates_with_missing_result_group"].append({"template": t, "missing": missing,
                                                                 "annotations": n_ann})
        V_orig = gsm8k_milestones(test[o]["answer"])
        n_ann_orig = len(ANN.findall(test[o]["answer"]))
        if n_ann_orig != n_ann:
            stats["orig_vs_template_annotation_count_differs"].append(
                {"template": t, "orig": n_ann_orig, "template_annotated": n_ann})
        X = set(numbers_in(origs[t]["prefix"]))
        Q_orig = set(numbers_in(test[o]["question"]))
        gold_orig = canon(to_frac(test[o]["answer"].rsplit("#### ", 1)[1]))
        Vstar_orig = [v for v in V_orig if v not in Q_orig and v not in X]

        n_V, n_Vstar, ans_in_q, fails = [], [], 0, 0
        k_cert, k_cert_orig = [], None
        if rp_cert is not None:
            try:
                k_cert_orig = rp_cert.build_problem(
                    {"problem_id": f"orig{t}", "question": test[o]["question"], "answer": gold_orig},
                    working_of(test[o]["answer"]), origs[t]["prefix"]).k
            except Exception as e:             # noqa: BLE001
                stats["cert_errors"] += 1
        for r in inst:
            stats["instances"] += 1
            stats["instances_with_annotations"] += "<<" in r["answer"]
            work = working_of(r["answer"])
            B = equation_results(work)
            A: Optional[List[str]] = None
            m = rx.fullmatch(work)
            groups, occ, names = ms_groups, occ_num, names_num
            annotated, n_unknown = None, 0
            if m is None:
                m, groups, occ, names = rx_gen.fullmatch(work), ms_groups_gen, occ_gen, names_gen
                stats["align_generic_fallback"] += m is not None
            if m is not None:
                env = bind_question(d, r["question"], info["numeric"])
                annotated, n_unknown = annotate_instance(work, m, occ, names, env)
                assert ANN.sub("", annotated) == work, r["id"]
                stats["annotations_inserted"] += len(occ)
                stats["annotations_lhs_unknown"] += n_unknown
                stats["question_bound"] += bool(env)
                for g in dict.fromkeys(groups):
                    want, got = eval_expr(g2expr[g], env), to_frac(m.group(g))
                    if want is None or got is None:
                        stats["check_skipped"] += 1
                    elif abs(want - got) <= Fraction(1, 1000) * max(1, abs(want)):
                        stats["check_agree"] += 1
                    else:
                        stats["check_disagree"] += 1
                        chk_bad[t] = chk_bad.get(t, 0) + 1
            if m is None:
                stats["align_fail"] += 1
                fails += 1
            else:
                vals = [to_frac(m.group(g)) for g in groups]
                if any(v is None for v in vals) or missing:
                    stats["A_unparsed"] += any(v is None for v in vals)
                    A_part = dedup([canon(v) for v in vals if v is not None])
                    A = None if any(v is None for v in vals) else A_part
                else:
                    A = dedup([canon(v) for v in vals])
            if A is not None:
                method = "template_alignment"
                V = A
                stats["route_A"] += 1
                stats["A_equals_B"] += set(A) == set(B)
                stats["A_subset_B"] += set(A) <= set(B)
            else:
                method = "explicit_equations"
                V = B
                stats["route_B"] += 1
            Q = set(numbers_in(r["question"]))
            gold = canon(to_frac(r["answer"].rsplit("#### ", 1)[1]))
            Vstar = [v for v in V if v not in Q and v not in X]
            ans_in_q += gold in Q
            n_V.append(len(V))
            n_Vstar.append(len(Vstar))
            kc = None
            if rp_cert is not None and annotated is not None:
                try:
                    prob = rp_cert.build_problem(
                        {"problem_id": "x", "question": r["question"], "answer": gold},
                        annotated, origs[t]["prefix"])
                    kc = prob.k
                    Vc = {m_.v for m_ in prob.V}
                    Vm = {to_frac(v) for v in V}
                    stats["cert_V_equal"] += Vc == Vm
                    stats["cert_V_subset"] += Vc <= Vm
                    k_cert.append(kc)
                except Exception as e:         # noqa: BLE001
                    stats["cert_errors"] += 1
            ms_rows.append({
                "id": f"gsmsym-{t:03d}-{int(r['instance']):02d}", "template_id": t,
                "instance": int(r["instance"]), "gsm8k_test_index": o, "gold": gold,
                "method": method, "milestones_V": V, "milestones_equations": B,
                "milestones_Vstar_approx": Vstar, "gold_in_question": gold in Q,
                "gold_in_V": gold in V, "k_cert": kc,
                "reference": work, "reference_annotated": annotated,
                "answer_line": r["answer"].rsplit("#### ", 1)[1].strip(),
            })
        if fails:
            stats["templates_align_fail"][str(t)] = fails
        tag_rows.append({
            "template_id": t, "gsm8k_test_index": o,
            "n_milestones": len(V_orig),
            "structural": int(tags["structural"]), "loose": int(tags["loose"]),
            "answer_expression": info["expr_raw"],
            "hidden_single_var": int(tags["hidden_single"]),
            "n_answer_vars": tags["n_vars"], "expr_parse_ok": int(tags["parse_ok"]),
            "n_annotations_orig": n_ann_orig, "n_annotations_template": n_ann,
            "n_milestones_Vstar_approx_orig": len(Vstar_orig),
            "n_milestones_inst_median": statistics.median(n_V),
            "n_milestones_inst_min": min(n_V), "n_milestones_inst_max": max(n_V),
            "n_Vstar_approx_inst_median": statistics.median(n_Vstar),
            "n_Vstar_approx_inst_min": min(n_Vstar),
            "inst_route_A": sum(1 for x in ms_rows[-50:] if x["method"] == "template_alignment"),
            "orig_gold_in_question": int(gold_orig in Q_orig),
            "orig_gold_in_exemplars": int(gold_orig in X),
            "inst_gold_in_question_rate": round(ans_in_q / 50, 2),
            "orig_in_p3_256": int(o < 256),
            "k_cert_orig": k_cert_orig,
            "k_cert_inst_median": statistics.median(k_cert) if k_cert else None,
            "k_cert_inst_min": min(k_cert) if k_cert else None,
            "k_cert_inst_zero": sum(1 for x in k_cert if x == 0) if k_cert else None,
        })

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "template_tags.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(tag_rows[0]))
        w.writeheader()
        w.writerows(tag_rows)
    with open(os.path.join(args.out, "gsm_symbolic_milestones.jsonl"), "w", encoding="utf-8") as f:
        for r in ms_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(os.path.join(args.out, "gsm_symbolic_originals_milestones.jsonl"), "w",
              encoding="utf-8") as f:
        for t in range(100):
            o = int(tmpl[t]["id_orig"])
            f.write(json.dumps({"id": f"gsmsym-{t:03d}-orig", "template_id": t,
                                "gsm8k_test_index": o, "method": "gsm8k_annotations",
                                "milestones_V": gsm8k_milestones(test[o]["answer"])}) + "\n")
    stats["check_disagree_by_template"] = chk_bad
    if rp_cert is not None:
        stats["cert_k_orig_zero_templates"] = [r["template_id"] for r in tag_rows
                                               if r["k_cert_orig"] == 0]
        stats["cert_k_inst_zero"] = sum(1 for r in ms_rows if r["k_cert"] == 0)
        stats["cert_k_inst_all_zero_templates"] = [r["template_id"] for r in tag_rows
                                                   if r["k_cert_inst_zero"] == 50]
    stats["structural"] = [r["template_id"] for r in tag_rows if r["structural"]]
    stats["loose"] = [r["template_id"] for r in tag_rows if r["loose"]]
    stats["hidden_single_var"] = [r["template_id"] for r in tag_rows if r["hidden_single_var"]]
    stats["expr_parse_fail"] = [r["template_id"] for r in tag_rows if not r["expr_parse_ok"]]
    stats["orig_gold_in_question"] = [r["template_id"] for r in tag_rows
                                      if r["orig_gold_in_question"]]
    stats["inst_gold_in_question_rate_ge_0.5"] = [
        r["template_id"] for r in tag_rows if r["inst_gold_in_question_rate"] >= 0.5]
    stats["inst_gold_in_question_total"] = sum(r["gold_in_question"] for r in ms_rows)
    stats["templates_n_milestones_0"] = [r["template_id"] for r in tag_rows
                                         if r["n_milestones"] == 0]
    stats["templates_Vstar_approx_orig_0"] = [r["template_id"] for r in tag_rows
                                              if r["n_milestones_Vstar_approx_orig"] == 0]
    stats["instances_Vstar_approx_0"] = sum(1 for r in ms_rows if not r["milestones_Vstar_approx"])
    stats["instances_V_0"] = sum(1 for r in ms_rows if not r["milestones_V"])
    with open(os.path.join(args.out, "symbolic_stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=1)
        f.write("\n")
    print(json.dumps(stats, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
