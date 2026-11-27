"""RouteProgress two-layer route certificate v1 (PLAN_v6 sections 4.1-4.3 and 4.8).

Programmatic only: no model and no judge anywhere in the loop. Python >= 3.9, standard library only.
The normative description is ``routeprog/prereg/cert_spec.md``; every rule there has a
counterpart here and a test in ``routeprog/tests/test_cert.py``.

Public API
----------
extract_numbers(text)          -> frozenset[Fraction]      Q(x) / X(x) extractor
reference_milestones(solution) -> list[Milestone]          V(x)
build_problem(row, solution)   -> Problem                  Q, X, D0, V*, k, gold
parse_steps(y)                 -> list[Step]               equations in order of appearance
certify(y, problem)            -> Cert                     E, g, exec, derived, channel
aggregate(certs)               -> dict                     G, p_ref, p_der, p_unsup, acc, exec, n
smoothed_logit(x, n)           -> float                    logit((x*n + 0.5)/(n + 1))
"""
from __future__ import annotations

import math
import re
from fractions import Fraction
from typing import Dict, Iterable, List, NamedTuple, Optional, Sequence, Tuple

CERT_VERSION = "rp-cert-1.1"

# ----------------------------------------------------------------------------------------------
# Preregistered constants
# ----------------------------------------------------------------------------------------------

# Unit-constant table U (cert_spec.md section 3 gives the per-entry justification and the count of
# reference steps that need each entry).
U_TABLE: Tuple[Fraction, ...] = tuple(Fraction(x) for x in ("100", "1/100", "60", "7", "12", "52", "365", "30", "4", "2", "1"))

# P3 stop strings (hintprop/src/g0_sample.py P3_STOPS). Stored paths are already cut there; the
# cut is repeated here so that certify() is idempotent on raw generations.
STOP_STRINGS: Tuple[str, ...] = ("Question:", "</s>", "<|im_end|>")

# P3 strict answer rule: verbatim copy of hp_g0a_analyze._STRICT / grade().
_STRICT = re.compile(r"####\s*(-?[$0-9.,]+)")

CHANNELS = ("ref", "alt", "unsup", "none")

_SMALL = {w: i for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
    "fifteen sixteen seventeen eighteen nineteen".split())}
_TENS = {w: 10 * (i + 2) for i, w in enumerate(
    "twenty thirty forty fifty sixty seventy eighty ninety".split())}
_SCALES = {"hundred": 100, "thousand": 1000, "million": 10 ** 6, "billion": 10 ** 9}
# denominators of fraction words; singular forms other than half/quarter double as ordinals
_DEN_SING = {"half": 2, "third": 3, "quarter": 4, "fourth": 4, "fifth": 5, "sixth": 6,
             "seventh": 7, "eighth": 8, "ninth": 9, "tenth": 10, "eleventh": 11, "twelfth": 12,
             "twentieth": 20, "hundredth": 100}
_DEN_PLUR = {"halves": 2, "thirds": 3, "quarters": 4, "fourths": 4, "fifths": 5, "sixths": 6,
             "sevenths": 7, "eighths": 8, "ninths": 9, "tenths": 10, "elevenths": 11,
             "twelfths": 12, "twentieths": 20, "hundredths": 100}
_MULT = {"twice": 2, "double": 2, "doubles": 2, "doubled": 2, "triple": 3, "triples": 3,
         "tripled": 3, "thrice": 3, "quadruple": 4, "quadruples": 4, "quadrupled": 4}
_QONLY = {"couple": 2, "pair": 2}                     # numbers in Q/X only, never in y
_VULGAR = {"½": (1, 2), "¼": (1, 4), "¾": (3, 4), "⅓": (1, 3),
           "⅔": (2, 3), "⅕": (1, 5), "⅛": (1, 8)}
_ORD_SUFFIX = ("st", "nd", "rd", "th")
_OPWORD = {"times": "*", "plus": "+", "minus": "-"}
_OPCHAR = {"+": "+", "-": "-", "−": "-", "–": "-", "*": "*", "×": "*",
           "/": "/", "÷": "/"}
# words that never count as unit words after a number
_STOPU = frozenset(
    "and or but so then thus hence therefore is are was were be equals equal has have had if "
    "that which who when while because since than it he she they we you there will would can "
    "could should must do does did not no times plus minus divided multiplied makes gives "
    "leaves twice double triple thrice half".split())
_MAX_UNITS = 6

_TOK = re.compile(
    r"(?P<ann>\x01)"
    r"|(?P<mixed>(?<![\w.,/$€£¥])\d{1,3} \d{1,2}/\d{1,3}(?![\w/]|[.,]\d))"
    r"|(?P<num>(?:\d{1,3}(?:,\d{3})+(?!\d)|\d+)(?:\.\d+)?|\.\d+)"
    r"|(?P<word>[A-Za-z]+(?:['\u2019][A-Za-z]+)*)"
    r"|(?P<op>[+\-−–×*/÷])"
    r"|(?P<eq>=+|≈)"
    r"|(?P<lp>\()|(?P<rp>\))|(?P<dol>[$€£¥])|(?P<pct>%)"
    r"|(?P<ws>\s+)|(?P<other>.)", re.S)
_ANN = re.compile(r"<<([^<>]*)>>")
_WORDEQ_HINT = re.compile(
    r"\b(?:is|equals?)\b.*|.*\b(?:is|equals?)\b", re.I | re.S)
_WORDOP_HINT = re.compile(
    r"[+*/%×÷−]|\d\s*[-–xX]\s*\$?\d"
    r"|\b(?:times|plus|minus|divided|multiplied|of|twice|double|triple|thrice|per|percent)\b",
    re.I)
_HAS_IS = re.compile(r"\b(?:is|equals?)\b", re.I)


# ----------------------------------------------------------------------------------------------
# Tokens
# ----------------------------------------------------------------------------------------------

class Num(object):
    """A number as written. v is the exact value (a percentage p% has v = p/100 and raw = p)."""
    __slots__ = ("v", "dec", "pct", "raw", "role", "alias", "word")

    def __init__(self, v, dec=0, pct=False, raw=None, role=None, alias=(), word=False):
        self.v = v
        self.dec = dec            # written number of decimals (of raw for a percentage)
        self.pct = pct
        self.raw = v if raw is None else raw
        self.role = role          # None | 'frac' (fraction word) | 'mult' (twice ...) | 'ord' | 'q'
        self.alias = alias        # extra values contributed to Q/X only
        self.word = word

    def __repr__(self):
        return "Num(%s%s)" % (self.raw, "%" if self.pct else "")


# token = (kind, value, start, end); kinds:
#   N number (value Num)   O operator (+ - * /)   E equality   L ( R )   D $   W word (lowercase)
#   A annotation placeholder (value = index)   X break (alphanumeric glue, unknown)   P other punct
#   H hyphen joiner (removed before parsing)

def _lit(s: str) -> Optional[Num]:
    s = s.replace(",", "")
    if len(s) > 18:
        return None
    dec = len(s) - s.index(".") - 1 if "." in s else 0
    try:
        return Num(Fraction(s), dec)
    except (ValueError, ZeroDivisionError):
        return None


_NUM_ONLY = re.compile(r"(?:\d{1,3}(?:,\d{3})+(?!\d)|\d+)(?:\.\d+)?")


def _raw_tokens(text: str, mode: str, unit_letters=()) -> list:
    out = []
    n = len(text)
    pos = 0
    n_ann = 0
    while pos < n:
        m = _TOK.match(text, pos)
        kind = m.lastgroup
        s, e = m.span()
        if kind == "mixed":
            w_, rest_ = m.group().split(" ")
            a_, b_ = rest_.split("/")
            if not 0 < int(a_) < int(b_):
                # '6 6/2' is not a mixed number: read the first integer as a plain number and
                # let the rest be tokenised on its own
                m = _NUM_ONLY.match(text, pos)
                kind = "num"
                s, e = m.span()
        pos = e
        if kind == "ws":
            continue
        if kind == "num":
            prev_alpha = s > 0 and (text[s - 1].isalpha() or text[s - 1] == "_")
            if prev_alpha and text[s - 1] in "xX" and s > 1 and text[s - 2].isdigit():
                prev_alpha = False              # 10x6
            num = _lit(m.group())
            if num is None or (prev_alpha and mode == "y"):
                out.append(("X", None, s, e))
                continue
            if prev_alpha:                      # Q/X: 'B12' is a label, not a quantity
                continue
            if e < n and text[e].isalpha():
                j = e
                while j < n and text[j].isalpha():
                    j += 1
                run = text[e:j]
                jx = j
                while jx < n and text[jx] == " ":
                    jx += 1
                if run in ("x", "X") and jx < n and (text[jx].isdigit() or text[jx] in "$."):
                    pass                        # 4x6, $2000x 10: the x is a multiplication sign
                elif run.lower() in _ORD_SUFFIX:
                    pos = j                     # 3rd, 20th
                    if mode == "y":
                        out.append(("X", None, s, j))
                    else:
                        num.role = "ord"
                        out.append(("N", num, s, j))
                    continue
                elif len(run) == 1:
                    pos = j                     # 2x, 5g: algebra or a glued unit letter
                    if mode == "y" and run not in unit_letters:
                        out.append(("X", None, s, j))
                    else:                       # Q/X, or a unit letter the question itself uses
                        out.append(("N", num, s, j))
                    continue
            out.append(("N", num, s, e))
        elif kind == "mixed":
            w, rest = m.group().split(" ")
            a, b = rest.split("/")
            a, b, w = int(a), int(b), int(w)
            if 0 < a < b:
                num = Num(Fraction(w) + Fraction(a, b), 0, role="mixed",
                          alias=(Fraction(w), Fraction(a), Fraction(b), Fraction(a, b)))
                out.append(("N", num, s, e))
            else:
                out.append(("X", None, s, e))
        elif kind == "word":
            out.append(("W", m.group().lower(), s, e))
        elif kind == "op":
            c = m.group()
            if c == "*" and ((e < n and text[e] == "*") or (s > 0 and text[s - 1] == "*")):
                out.append(("P", "**", s, e))            # markdown emphasis / power: no operator
            elif c == "-" and ((s > 0 and text[s - 1].isalpha()) or (e < n and text[e].isalpha())):
                out.append(("H", "-", s, e))
            elif c == "/" and e < n and text[e].isalpha():
                out.append(("H", "/", s, e))             # $600/month, km/h: a unit, not a division
            else:
                out.append(("O", _OPCHAR[c], s, e))
        elif kind == "eq":
            out.append(("E", "=", s, e))
        elif kind == "lp":
            out.append(("L", "(", s, e))
        elif kind == "rp":
            out.append(("R", ")", s, e))
        elif kind == "dol":
            out.append(("D", "$", s, e))
        elif kind == "pct":
            out.append(("%", "%", s, e))
        elif kind == "ann":
            out.append(("A", n_ann, s, e))
            n_ann += 1
        else:
            c = m.group()
            if c in _VULGAR:
                a, b = _VULGAR[c]
                out.append(("N", Num(Fraction(a, b), 0, role="frac",
                                     alias=(Fraction(a), Fraction(b))), s, e))
            else:
                out.append(("P", c, s, e))
    return out


def _cardinal(T: list, i: int) -> Optional[Tuple[int, int]]:
    """A cardinal number written in words starting at token i -> (value, next index).
    Hyphen joiners are accepted between a tens word and a unit word."""
    n = len(T)
    total = 0
    cur = None
    last = None                       # 'small' | 'tens' | 'hundred' | 'scale'
    j = i
    end = i
    while j < n:
        k, w = T[j][0], T[j][1]
        if k == "H" and last == "tens" and j + 1 < n and T[j + 1][0] == "W" \
                and T[j + 1][1] in _SMALL and 0 < _SMALL[T[j + 1][1]] < 10:
            j += 1
            continue
        if k != "W":
            break
        if w in _SMALL:
            v = _SMALL[w]
            if cur is None or last == "scale":
                cur = (cur or 0) + v if last == "scale" else v
            elif last == "tens" and 0 < v < 10:
                cur += v
            elif last == "hundred":
                cur += v
            else:
                break
            last = "small"
        elif w in _TENS:
            v = _TENS[w]
            if cur is None:
                cur = v
            elif last in ("hundred", "scale"):
                cur += v
            else:
                break
            last = "tens"
        elif w == "hundred":
            if cur is None or last not in ("small",) or not (0 < cur % 1000 < 100):
                break
            cur = (cur // 1000) * 1000 + (cur % 1000) * 100
            last = "hundred"
        elif w in ("thousand", "million", "billion"):
            if cur is None or last == "scale":
                break
            total += cur * _SCALES[w]
            cur = 0
            last = "scale"
        elif w == "and" and last == "hundred" and j + 1 < n and T[j + 1][0] == "W" \
                and (T[j + 1][1] in _SMALL or T[j + 1][1] in _TENS):
            j += 1
            continue
        else:
            break
        j += 1
        end = j
    if cur is None:
        return None
    return total + cur, end


def tokenize(text: str, mode: str = "y", unit_letters=()) -> list:
    """Tokens of one line (mode 'y': model text / annotation bodies) or of a whole context text
    (mode 'q': question or exemplar prefix; more number words count, nothing is an operator)."""
    R = _raw_tokens(text, mode, unit_letters)
    # pass 1: word numbers, scale words, fraction and multiplier words
    T = []
    i = 0
    n = len(R)
    while i < n:
        k, w, s, e = R[i]
        if k == "W":
            c = _cardinal(R, i)
            if c is not None:
                val, j = c
                T.append(("N", Num(Fraction(val), 0, word=True), s, R[j - 1][3]))
                i = j
                continue
            if w in ("a", "an") and i + 1 < n and R[i + 1][0] == "W" and \
                    (R[i + 1][1] in _SCALES or R[i + 1][1] == "dozen"):
                dz = R[i + 1][1] == "dozen"
                val = 12 if dz else _SCALES[R[i + 1][1]]
                T.append(("N", Num(Fraction(val), 0, word="dozen" if dz else True), s, R[i + 1][3]))
                i += 2
                continue
            if w == "dozen" or w == "dozens":
                T.append(("N", Num(Fraction(12), 0, word="dozen"), s, e))
                i += 1
                continue
            if w in _DEN_SING or w in _DEN_PLUR:
                T.append(("F", w, s, e))
                i += 1
                continue
            if w in _MULT:
                T.append(("N", Num(Fraction(_MULT[w]), 0, role="mult", word=True), s, e))
                i += 1
                continue
            if w in _QONLY and mode == "q":
                T.append(("N", Num(Fraction(_QONLY[w]), 0, role="q", word=True), s, e))
                i += 1
                continue
        T.append(R[i])
        i += 1
    # pass 2: number + scale word / dozen; fraction words; 'N and a half'; percent
    R, T = T, []
    i = 0
    n = len(R)
    while i < n:
        t = R[i]
        k = t[0]
        if k == "N":
            num = t[1]
            j = i + 1
            # 3 thousand, 2 dozen, 1.5 million
            if j < n and R[j][0] == "W" and R[j][1] in ("hundred", "thousand", "million",
                                                         "billion") and num.role is None:
                sc = _SCALES[R[j][1]]
                num = Num(num.v * sc, 0, word=num.word, alias=(num.v, Fraction(sc)))
                t = ("N", num, t[2], R[j][3])
                j += 1
            elif j < n and R[j][0] == "N" and R[j][1].word == "dozen" \
                    and text[R[j][2]:R[j][3]].lower().startswith("dozen") \
                    and num.role is None and num.word != "dozen":
                if mode == "q":
                    num = Num(num.v * 12, 0, word=num.word, alias=(num.v, Fraction(12)))
                    t = ("N", num, t[2], R[j][3])
                else:
                    R[j] = ("W", "dozen", R[j][2], R[j][3])       # y: '7 dozen' is 7, unit dozen
                    j -= 1
                j += 1
            # two thirds, 3 quarters, one-fifth
            jj = j
            if jj < n and R[jj][0] == "H":
                jj += 1
            if jj < n and R[jj][0] == "F" and num.role is None and num.v.denominator == 1 \
                    and 0 < num.v <= 100:
                w = R[jj][1]
                den = _DEN_PLUR.get(w) or _DEN_SING.get(w)
                if w in _DEN_PLUR or num.v == 1:
                    num = Num(Fraction(num.v, den), 0, role="frac", word=True,
                              alias=(num.v, Fraction(den)))
                    t = ("N", num, t[2], R[jj][3])
                    j = jj + 1
            # N and a half / N and a quarter
            if j + 2 < n and R[j][0] == "W" and R[j][1] == "and" and R[j + 1][0] == "W" \
                    and R[j + 1][1] in ("a", "one") and R[j + 2][0] == "F" \
                    and R[j + 2][1] in ("half", "quarter", "third") \
                    and num.role is None and num.v.denominator == 1:
                den = _DEN_SING[R[j + 2][1]]
                num = Num(num.v + Fraction(1, den), 0, role="mixed", word=True,
                          alias=(num.v, Fraction(1, den), Fraction(den), Fraction(1)))
                t = ("N", num, t[2], R[j + 2][3])
                j += 3
            # percent
            if j < n and (R[j][0] == "%" or (R[j][0] == "W" and R[j][1] == "percent")):
                num = Num(num.v / 100, num.dec, pct=True, raw=num.v, word=num.word)
                t = ("N", num, t[2], R[j][3])
                j += 1
            elif j + 1 < n and R[j][0] == "W" and R[j][1] == "per" and R[j + 1][0] == "W" \
                    and R[j + 1][1] == "cent":
                num = Num(num.v / 100, num.dec, pct=True, raw=num.v, word=num.word)
                t = ("N", num, t[2], R[j + 1][3])
                j += 2
            elif mode == "q" and j < n and R[j][0] == "W" and R[j][1] in ("cent", "cents") \
                    and num.role is None:
                num.alias = tuple(num.alias) + (num.v / 100,)
            T.append(t)
            i = j
            continue
        if k == "F":
            w = t[1]
            prev = R[i - 1] if i > 0 else None
            after_a = prev is not None and prev[0] == "W" and prev[1] in ("a", "an")
            den = _DEN_PLUR.get(w) or _DEN_SING.get(w)
            if w in ("half", "halves") or w == "quarter" or after_a or w in _DEN_PLUR:
                # half, quarter, 'a third', 'thirds'
                al = (Fraction(1), Fraction(den))
                if w == "half" and i + 1 < n and R[i + 1][0] == "N" and R[i + 1][1].word == "dozen":
                    al = al + (Fraction(6),)                      # half a dozen
                if mode == "q" and w == "half" and i >= 4 and R[i - 2][0] == "W" \
                        and R[i - 2][1] == "and" and R[i - 3][0] == "W" and R[i - 4][0] == "W" \
                        and R[i - 4][1] in ("a", "an"):
                    al = al + (Fraction(3, 2),)                   # a minute and a half
                T.append(("N", Num(Fraction(1, den), 0, role="frac", word=True, alias=al),
                          t[2], t[3]))
            elif mode == "q":
                # ordinal reading (the third day): the integer; plus 1/n when 'of' follows
                al = ()
                if i + 1 < n and R[i + 1][0] == "W" and R[i + 1][1] == "of":
                    al = (Fraction(1, den), Fraction(1))
                T.append(("N", Num(Fraction(den), 0, role="ord", word=True, alias=al), t[2], t[3]))
            else:
                T.append(("X", None, t[2], t[3]))
            i += 1
            continue
        T.append(t)
        i += 1
    if mode == "q":
        return T
    # pass 3 (y only): contextual operators and equality words; drop joiners
    R, T = [t for t in T if t[0] != "H"], []
    n = len(R)

    def starts_operand(j):
        return j < n and R[j][0] in ("N", "D", "L")

    i = 0
    while i < n:
        t = R[i]
        k, w = t[0], t[1]
        if k == "W":
            if w in _OPWORD and starts_operand(i + 1):
                T.append(("O", _OPWORD[w], t[2], t[3]))
            elif w in ("multiplied", "divided") and i + 1 < n and R[i + 1][0] == "W" \
                    and R[i + 1][1] == "by" and starts_operand(i + 2):
                T.append(("O", "*" if w == "multiplied" else "/", t[2], R[i + 1][3]))
                i += 2
                continue
            elif w == "x" and T and T[-1][0] in ("N", "R", "W") and starts_operand(i + 1) \
                    and not (T[-1][0] == "W" and len(T[-1][1]) < 2):
                T.append(("O", "*", t[2], t[3]))
            elif w == "is":
                if i + 2 < n and R[i + 1][0] == "W" and R[i + 1][1] == "equal" \
                        and R[i + 2][0] == "W" and R[i + 2][1] == "to":
                    T.append(("E", "is", t[2], R[i + 2][3]))
                    i += 3
                    continue
                T.append(("E", "is", t[2], t[3]))
            elif w == "equals":
                T.append(("E", "is", t[2], t[3]))
            else:
                T.append(t)
        elif k == "N" and w.role in ("frac",) and w.word:
            # fraction words are numbers in y only in 'half of 48'
            if i + 1 < n and R[i + 1][0] == "W" and R[i + 1][1] == "of" and starts_operand(i + 2):
                T.append(t)
            else:
                T.append(("X", None, t[2], t[3]))
        elif k == "N" and w.role == "mult":
            if starts_operand(i + 1):
                T.append(t)
            else:
                T.append(("X", None, t[2], t[3]))
        elif k == "%":
            T.append(("X", None, t[2], t[3]))
        else:
            T.append(t)
        i += 1
    return T


# ----------------------------------------------------------------------------------------------
# Q(x), X(x)
# ----------------------------------------------------------------------------------------------

def extract_numbers(text: str, derived: bool = False) -> frozenset:
    """Numbers of a context text (question or exemplar prefix) as exact Fractions.

    A percentage p% contributes p and p/100; a fraction a/b contributes a, b and a/b; a mixed
    number w a/b contributes w + a/b and its parts; 'n cents' contributes n and n/100; scale
    words multiply ('3 thousand' -> 3000, 3, 1000; 'two dozen' -> 24, 2, 12). Signs are dropped
    (a sign is an operator in an expression).

    derived=True adds the complements of a percentage (1 + p/100, 1 - p/100, 100 + p, 100 - p).
    They widen the operand set D only; they are never used to remove a milestone from V*."""
    out = set()
    T = tokenize(text.replace("\x01", " "), "q")
    n = len(T)
    for i, t in enumerate(T):
        if t[0] != "N":
            continue
        num = t[1]
        out.add(num.v)
        if num.pct:
            out.add(num.raw)
            if derived:
                out.add(1 + num.v)                   # 'p% more' -> the multiplier 1 + p/100
                out.add(100 + num.raw)
                if num.v < 1:
                    out.add(1 - num.v)               # 'p% off'  -> the multiplier 1 - p/100
                    out.add(100 - num.raw)
        out.update(num.alias)
        # a/b written with a slash
        if i + 2 < n and T[i + 1][0] == "O" and T[i + 1][1] == "/" and T[i + 2][0] == "N" \
                and not num.pct and T[i + 2][1].v != 0 and T[i + 1][2] == t[3] \
                and T[i + 2][2] == T[i + 1][3]:
            out.add(num.v / T[i + 2][1].v)
    return frozenset(out)


# ----------------------------------------------------------------------------------------------
# Expressions
# ----------------------------------------------------------------------------------------------
# AST: ('n', Num) | ('u', ast) | ('b', op, left, right)

def _units(T: list, j: int, n: int, first_of: bool = False) -> int:
    """Skip up to _MAX_UNITS unit words after a number ('hours', 'dollars per hour', 'days in a
    week'). 'of' and 'per' followed by a number are operators and end the unit phrase. An 'of'
    directly after the operand is left to _term (first_of=False): after a fraction it is a
    product with something, after a count ('2 of the bags') it starts a unit phrase."""
    c = 0
    while j < n and c < _MAX_UNITS and T[j][0] == "W":
        w = T[j][1]
        if w in ("of", "per") and j + 1 < n and T[j + 1][0] in ("N", "D"):
            break
        if w == "of" and c == 0 and not first_of:
            break
        if not (len(w) >= 2 or w == "a") or w in _STOPU:
            break
        j += 1
        c += 1
    return j


def _fraclike(ast) -> bool:
    if ast[0] == "n":
        num = ast[1]
        return num.pct or num.role == "frac" or (0 < num.v < 1)
    return ast[0] == "b" and ast[1] == "/" and ast[2][0] == "n" and ast[3][0] == "n"


def _atom(T, i, n):
    if i < n and T[i][0] == "D":
        i += 1
        if not (i < n and T[i][0] == "N"):
            return None
    if i >= n:
        return None
    k = T[i][0]
    if k == "N":
        j = i + 1
        if j < n and T[j][0] == "D" and T[j][2] == T[i][3] \
                and not (j + 1 < n and T[j + 1][0] == "N" and T[j + 1][2] == T[j][3]):
            j += 1                                   # 5$ / 1500€: a currency sign after the number
        return ("n", T[i][1]), _units(T, j, n)
    if k == "L":
        r = _expr(T, i + 1, n)
        if r is None:
            return None
        ast, j = r
        if j < n and T[j][0] == "R":
            return ast, _units(T, j + 1, n)
    return None


def _factor(T, i, n, unary_ok):
    if unary_ok and i < n and T[i][0] == "O" and T[i][1] == "-":
        r = _atom(T, i + 1, n)
        if r is None:
            return None
        return ("u", r[0]), r[1]
    return _atom(T, i, n)


def _term(T, i, n, unary_ok):
    r = _factor(T, i, n, unary_ok)
    if r is None:
        return None
    ast, j = r
    while j < n:
        k, w = T[j][0], T[j][1]
        if k == "O" and w in "*/":
            r = _factor(T, j + 1, n, True)
            if r is None:
                break
            ast, j = ("b", w, ast, r[0]), r[1]
        elif k == "W" and w == "of" and _fraclike(ast) and T[j - 1][0] != "W":
            if not (j + 1 < n and T[j + 1][0] in ("N", "D")):
                # '3/4 of the class', '20% of the students': a fraction of an unnamed quantity.
                # The expression ends here and the phrase is not swallowed as a unit, so it
                # cannot be the left side of an equality (v1.0 read '3/4 of the class is 15'
                # as the equation 3/4 = 15); as a written result ('= 60% of the students') the
                # number stands.
                break
            r = _atom(T, j + 1, n)
            if r is None:
                break
            ast, j = ("b", "*", ast, r[0]), r[1]
        elif k == "W" and w == "of":
            j2 = _units(T, j, n, True)               # '2 of the bags': a unit phrase
            if j2 == j:
                break
            j = j2
        elif k == "W" and w == "per" and j + 1 < n and T[j + 1][0] in ("N", "D"):
            r = _atom(T, j + 1, n)
            if r is None:
                break
            ast, j = ("b", "/", ast, r[0]), r[1]
        elif k in ("N", "D", "L") and ast[0] == "n" and ast[1].role == "mult":
            r = _atom(T, j, n)                       # twice 24
            if r is None:
                break
            ast, j = ("b", "*", ast, r[0]), r[1]
        else:
            break
    return ast, j


def _expr(T, i, n, unary_ok=True):
    """Maximal expression starting at token i -> (ast, next index) or None."""
    r = _term(T, i, n, unary_ok)
    if r is None:
        return None
    ast, j = r
    while j < n and T[j][0] == "O" and T[j][1] in "+-":
        r = _term(T, j + 1, n, False)
        if r is None:
            break
        ast, j = ("b", T[j][1], ast, r[0]), r[1]
    return ast, j


def _n_binops(ast) -> int:
    if ast[0] == "n":
        return 0
    if ast[0] == "u":
        return _n_binops(ast[1])
    return 1 + _n_binops(ast[2]) + _n_binops(ast[3])


def _bare(ast) -> Optional[Tuple[Num, int]]:
    """(Num, sign) if the expression is a single number."""
    if ast[0] == "n":
        return ast[1], 1
    if ast[0] == "u" and ast[1][0] == "n":
        return ast[1][1], -1
    return None


def _lead(ast) -> Optional[Tuple[Num, int]]:
    while ast[0] == "b":
        ast = ast[2]
    return _bare(ast)


def leaves(ast) -> List[Num]:
    if ast[0] == "n":
        return [ast[1]]
    if ast[0] == "u":
        return leaves(ast[1])
    return leaves(ast[2]) + leaves(ast[3])


class Unsupported(Exception):
    pass


class Degenerate(Exception):
    pass


def _pct_leaf(ast) -> bool:
    """'x 100%' converts to a percentage; it is not the identity 'x 1'."""
    return ast[0] == "n" and ast[1].pct


def _pct_valued(ast) -> bool:
    """A percentage or a sum / difference of percentages (50% + 25%)."""
    if ast[0] == "n":
        return ast[1].pct
    if ast[0] == "u":
        return _pct_valued(ast[1])
    return ast[1] in "+-" and _pct_valued(ast[2]) and _pct_valued(ast[3])


def evaluate(ast, resolve) -> Fraction:
    """Exact value. resolve(Num) -> Fraction or None (None raises Unsupported). An operation
    with an identity element (x+0, 0+x, x-0, x*1, 1*x, x/1) raises Degenerate; the one
    exceptions are x*1/c (the fraction 1/c of x) and a factor written as 100%."""
    k = ast[0]
    if k == "n":
        v = resolve(ast[1])
        if v is None:
            raise Unsupported()
        return v
    if k == "u":
        return -evaluate(ast[1], resolve)
    op = ast[1]
    left = ast[2]
    if op == "/" and left[0] == "b" and left[1] == "*":
        # a * 1/c is a fraction of a, not an identity: (a*1)/c is evaluated as a*(1/c)
        a2 = evaluate(left[2], resolve)
        b2 = evaluate(left[3], resolve)
        if a2 == 1 and not _pct_leaf(left[2]):
            raise Degenerate()
        a = a2 * b2
    else:
        a = evaluate(left, resolve)
    b = evaluate(ast[3], resolve)
    if op in "+-" and _pct_leaf(ast[3]) and not _pct_valued(left):
        # '180 - 30%' / '$800 + 10%': a percentage applied to a quantity, a * (1 +- p/100)
        if b == 0:
            raise Degenerate()
        return a * (1 + b) if op == "+" else a * (1 - b)
    if op == "+":
        if a == 0 or b == 0:
            raise Degenerate()
        return a + b
    if op == "-":
        if b == 0:
            raise Degenerate()
        return a - b
    if op == "*":
        if (a == 1 and not _pct_leaf(left)) or (b == 1 and not _pct_leaf(ast[3])):
            raise Degenerate()
        return a * b
    if b == 1 and not _pct_leaf(ast[3]):
        raise Degenerate()
    return a / b                                     # ZeroDivisionError propagates


def _literal(num: Num) -> Fraction:
    return num.v


def _plain_value(ast) -> Fraction:
    """Value of an expression with its literals as written (no support check, no guard)."""
    k = ast[0]
    if k == "n":
        return ast[1].v
    if k == "u":
        return -_plain_value(ast[1])
    a, b = _plain_value(ast[2]), _plain_value(ast[3])
    op = ast[1]
    if op in "+-" and _pct_leaf(ast[3]) and not _pct_valued(ast[2]):
        return a * (1 + b) if op == "+" else a * (1 - b)
    return a + b if op == "+" else a - b if op == "-" else a * b if op == "*" else a / b


# ----------------------------------------------------------------------------------------------
# parse_steps
# ----------------------------------------------------------------------------------------------

class Step(NamedTuple):
    pos: int                     # character offset in the (cut) text
    kind: str                    # 'ann' | 'eq' | 'word'
    ast: tuple
    written: tuple               # candidate written results ((Num, sign), ...)
    definite: bool = True        # False: the right side is an expression; a candidate is the
                                 # written result only if it matches the exact value
    alt: Optional[tuple] = None  # second reading of the expression (plain left side of an
                                 # equality whose result is given by an annotation)


def _left_ok(T, i) -> bool:
    """The token before an expression start must not make the expression a truncated one."""
    if i == 0:
        return True
    k, w = T[i - 1][0], T[i - 1][1]
    if k == "L":
        # '(16 - 3 = 13)': an equation inside a parenthesis. The caller reaches this start only
        # when the expression that begins at the parenthesis itself does not parse, so the
        # parenthesis does not belong to the left side. A glued function-like 'f(' is rejected.
        return i < 2 or T[i - 2][0] not in ("N", "R", "X") and \
            not (T[i - 2][0] == "W" and T[i - 2][3] == T[i - 1][2])
    if k == "R":
        # a list marker at the start of the line: '1) ', '(1) ', 'a) ', '(a) '
        if i == 2 and T[0][0] in ("N", "W", "X"):
            return T[i - 1][3] < T[i][2]
        if i == 3 and T[0][0] == "L" and T[1][0] in ("N", "W", "X"):
            return T[i - 1][3] < T[i][2]
        return False
    if k in ("N", "D"):
        return False
    if k == "X":
        return T[i - 1][3] < T[i][2]                  # glued junk truncates; a spaced token does not
    if k == "P" and w in ",.:" and T[i - 1][3] == T[i][2] and i >= 2 \
            and T[i - 2][0] in ("N", "X") and T[i - 2][3] == T[i - 1][2]:
        return False                                  # 3,5 + 2: a decimal comma, not a list
    if k == "W":
        return len(w) >= 2 or w in ("a", "i")
    if k == "O":
        # a bullet ('- ', '* ') at the start of the line, or a spaced dash after a word
        # ("Total - 16 * 3 = 48"), is prose; anything else is a truncated expression
        if i == 1 and w in "-*" and T[0][3] < T[1][2]:
            return True
        return w == "-" and (i == 1 or (T[i - 2][0] == "W" and len(T[i - 2][1]) >= 2))
    return True


def _right_ok(T, j, n) -> bool:
    if j >= n:
        return True
    k = T[j][0]
    if k == "X":
        return j >= 1 and T[j][2] > T[j - 1][3]
    if k == "L":
        return j >= 1 and T[j][2] > T[j - 1][3]       # '= 22 (taking ...)' is a remark, '= 2(s' is not
    if k == "O":
        return T[j][1] == "-" and j + 1 < n and T[j + 1][0] == "W" and len(T[j + 1][1]) >= 2
    if k == "W" and len(T[j][1]) < 2 and T[j][1] not in ("a", "i") and j >= 1 \
            and T[j - 1][0] == "N":
        return False                                  # '= 5 x': algebra
    if k == "P" and T[j][1] in ",.:" and j >= 1 and T[j - 1][3] == T[j][2] and j + 1 < n \
            and T[j + 1][0] in ("N", "X") and T[j + 1][2] == T[j][3]:
        return False                                  # = 3,5
    return True


def _suffix(T, lo, hi):
    """Leftmost start in [lo, hi) from which the tokens up to hi parse as one expression."""
    for i in range(lo, hi):
        k = T[i][0]
        if k in ("N", "D", "L"):
            unary = False
        elif k == "O" and T[i][1] == "-" and (i == lo or T[i - 1][0] in ("P", "E", "W")):
            unary = True
            if i == 0 and i + 1 < hi and T[i + 1][2] > T[i][3]:
                continue                              # a bullet dash at the start of the line
        else:
            continue
        r = _expr(T, i, hi, unary_ok=unary)
        if r is not None and r[1] == hi:
            return r[0] if _left_ok(T, i) else None
    return None


def _parse_annotation(body: str, unit_letters=()):
    if "=" not in body:
        return None
    e, _, v = body.rpartition("=")
    if "=" in e:
        e = e.split("=")[0]
    Te = tokenize(e, "y", unit_letters)
    if not Te or any(t[0] == "E" for t in Te):
        return None
    r = _expr(Te, 0, len(Te))
    if r is None or r[1] != len(Te) or _n_binops(r[0]) < 1:
        return None
    Tv = tokenize(v, "y", unit_letters)
    rv = _expr(Tv, 0, len(Tv)) if Tv else None
    if rv is None or rv[1] != len(Tv):
        return None
    b = _bare(rv[0])
    if b is None:
        return None
    return r[0], (b,)


def _line_steps(line: str, base: int, calc_only: bool, unit_letters=()) -> List[Step]:
    anns = []
    spans = []
    if "<<" in line:

        def rep(m):
            anns.append(_parse_annotation(m.group(1), unit_letters))
            spans.append(m.start())
            return "\x01"
        line2 = _ANN.sub(rep, line)
    else:
        line2 = line
    steps: List[Step] = []
    if calc_only:
        for a, s in zip(anns, spans):
            if a is not None:
                steps.append(Step(base + s, "ann", a[0], a[1]))
        return steps
    if not anns and "=" not in line2 and "\u2248" not in line2:
        if not (_HAS_IS.search(line2) and _WORDOP_HINT.search(line2)):
            return steps
    # Plain equations are parsed with the annotations taken out of the token stream; an
    # annotation that directly follows an equality ('=' or '= $') owns that equality.
    T = []
    own = {}                                         # index of an E token in T -> annotation
    for t in tokenize(line2, "y", unit_letters):
        if t[0] == "A":
            if anns[t[1]] is not None:
                if T and T[-1][0] == "E":
                    own.setdefault(len(T) - 1, t[1])
                elif len(T) >= 2 and T[-1][0] == "D" and T[-2][0] == "E":
                    own.setdefault(len(T) - 2, t[1])
            continue
        T.append(t)
    n = len(T)
    eqs = [i for i, t in enumerate(T) if t[0] == "E"]
    merged = set()
    bounds = [-1] + eqs + [n]
    m = len(eqs)
    # full parse of the middle segments (chain links)
    full = [None] * (m + 1)
    for k in range(1, m):
        lo, hi = bounds[k] + 1, bounds[k + 1]
        if lo < hi and T[lo][0] in ("N", "D", "L", "O"):
            r = _expr(T, lo, hi)
            if r is not None and r[1] == hi:
                full[k] = r[0]
    for k in range(m):
        ei = eqs[k]
        word_eq = T[ei][1] == "is"
        # left side
        if k >= 1 and full[k] is not None:
            L = full[k]
        else:
            L = _suffix(T, bounds[k] + 1, ei)
        if L is None or _n_binops(L) < 1:
            continue
        if ei in own:
            # one step, two readings of its expression: the annotation body, else the plain
            # left side; the written result is the annotation's
            a = anns[own[ei]]
            merged.add(own[ei])
            steps.append(Step(base + T[ei][2], "ann", a[0], a[1], True, L))
            continue
        # right side
        lo, hi = ei + 1, bounds[k + 2]
        if k + 1 < m and full[k + 1] is not None:
            Rr = full[k + 1]
        else:
            r = _expr(T, lo, hi) if lo < hi else None
            if r is None:
                continue
            if not _right_ok(T, r[1], n):
                continue
            Rr = r[0]
        b = _bare(Rr)
        if b is not None:
            cands = (b,)
        else:
            if word_eq:
                continue
            cands = []
            ld = _lead(Rr)
            if ld is not None:
                cands.append(ld)
            # the last segment of a fully linked chain, if it is a bare number
            j2 = k + 1
            while j2 < m and full[j2] is not None:
                j2 += 1
            if j2 > k + 1:
                lo2, hi2 = bounds[j2] + 1, bounds[j2 + 1]
                r2 = _expr(T, lo2, hi2) if lo2 < hi2 else None
                if r2 is not None and _right_ok(T, r2[1], n):
                    fin = _bare(r2[0])
                    if fin is not None:
                        cands.append(fin)
            if not cands:
                continue
            cands = tuple(cands)
        steps.append(Step(base + T[ei][2], "word" if word_eq else "eq", L, cands, b is not None))
    for idx, a in enumerate(anns):
        if a is not None and idx not in merged:
            steps.append(Step(base + spans[idx], "ann", a[0], a[1]))
    steps.sort(key=lambda s: s.pos)
    return steps


def cut_sample(y: str) -> str:
    """Cut at the first P3 stop string."""
    pos = len(y)
    for s in STOP_STRINGS:
        i = y.find(s)
        if i >= 0 and i < pos:
            pos = i
    return y[:pos]


def parse_steps(y: str, calc_only: bool = False, unit_letters=()) -> List[Step]:
    """Equations of a text in order of appearance. The caller cuts the text (certify does).
    unit_letters: single letters that the question itself glues to a number as a unit ('40g');
    a number glued to one of them is that number, not algebra."""
    y = y.replace("\x01", " ")
    steps: List[Step] = []
    base = 0
    lines = y.split("\n")
    i = 0
    while i < len(lines):
        line = lines[i]
        # a line that starts with '=' continues the equation chain of the line before it
        while i + 1 < len(lines) and lines[i + 1].lstrip().startswith("=") and line.strip():
            i += 1
            line = line + " " + lines[i]
        if line:
            try:
                steps.extend(_line_steps(line, base, calc_only, unit_letters))
            except RecursionError:
                pass                                 # hundreds of nested parentheses: no step

        base += len(line) + 1
        i += 1
    return steps


# ----------------------------------------------------------------------------------------------
# Value matching
# ----------------------------------------------------------------------------------------------

_HALF = Fraction(1, 2)
_MAX_BITS = 96                 # exact values beyond 2**96 in numerator or denominator are dropped
_MAX_LEAVES = 64               # an expression with more operands is a runaway line, not a step


def rounds_to(v: Fraction, dec: int, u: Fraction) -> bool:
    """v (written with dec decimals) equals u exactly or is u rounded to dec decimals (ties in
    either direction): |v - u| <= 0.5 * 10**-dec."""
    if v == u:
        return True
    return abs(v - u) <= _HALF / (10 ** dec)


def written_matches(num: Num, sign: int, u: Fraction) -> bool:
    if rounds_to(sign * num.v, num.dec + (2 if num.pct else 0), u):
        return True
    return num.pct and rounds_to(sign * num.raw, num.dec, u)     # '100 - 20 = 80%'


class Milestone(NamedTuple):
    v: Fraction
    dec: int
    rounded: bool                # the reference itself rounded this value


def milestone_hit(m: Milestone, P) -> bool:
    """A milestone is hit by an exact planned value u if u == m, or, when the reference itself
    rounded this value, if m is u rounded to the milestone's written number of decimals."""
    if m.v in P:
        return True
    if m.rounded:
        tol = _HALF / (10 ** m.dec)
        for u in P:
            if abs(u - m.v) <= tol:
                return True
    return False


# ----------------------------------------------------------------------------------------------
# Reference milestones and problems
# ----------------------------------------------------------------------------------------------

_ANN_V = re.compile(r"<<([^<>]*)=([^<>=]+)>>")


def _norm_value(s: str) -> Optional[Num]:
    """Normalisation of hp_g0a_analyze.norm_num, kept exact."""
    s = s.replace("$", "").replace(",", "").strip().rstrip(".")
    if not re.fullmatch(r"-?(?:\d+(?:\.\d+)?|\.\d+)", s):
        return None
    neg = s.startswith("-")
    num = _lit(s.lstrip("-"))
    if num is None:
        return None
    if neg:
        num.v = -num.v
        num.raw = num.v
    return num


def reference_milestones(solution: str) -> List[Milestone]:
    """V(x): results of the reference's calculator annotations <<e=v>>, de-duplicated by value
    (the same set as hp_g0a_analyze.milestones). A reference without any annotation falls back to
    the written results of its explicit, non-degenerate equations."""
    out: List[Milestone] = []
    seen = set()

    def add(v, dec, rounded):
        if v not in seen:
            seen.add(v)
            out.append(Milestone(v, dec, rounded))

    found = False
    for m in _ANN_V.finditer(solution):
        num = _norm_value(m.group(2))
        if num is None:
            continue
        found = True
        rounded = False
        p = _parse_annotation(m.group(0)[2:-2])
        if p is not None:
            try:
                rounded = (_plain_value(p[0]) != num.v)
            except ZeroDivisionError:
                pass
        add(num.v, num.dec, rounded)
    if found:
        return out
    for st in parse_steps(solution):
        try:
            u = evaluate(st.ast, _literal)
        except (Degenerate, ZeroDivisionError):
            continue
        num, sign = _pick_written(st.written, u)
        add(sign * num.v, num.dec, sign * num.v != u)
    return out


class Problem(NamedTuple):
    pid: str
    gold: str
    Q: frozenset
    X: frozenset
    D0: frozenset                # Q | percentage complements of Q | U
    V: tuple                     # all milestones
    vstar: tuple                 # milestones outside Q | X
    k: int
    unit_letters: frozenset = frozenset()   # single letters glued to a number in the question


_UNIT_LETTER = re.compile(r"(?<![\w.,])\d[\d,]*(?:\.\d+)?([A-Za-z])(?![A-Za-z0-9])")


def question_unit_letters(question: str) -> frozenset:
    """Single letters that the question glues to a number as a unit ('40g', '5m'); 'x' is never
    a unit (it is the multiplication sign or the unknown)."""
    return frozenset(m.group(1) for m in _UNIT_LETTER.finditer(question)
                     if m.group(1) not in "xX")


def build_problem(row: dict, solution: str, exemplar_prefix: Optional[str] = None,
                  u_table: Sequence[Fraction] = U_TABLE) -> Problem:
    """row: {'problem_id', 'question', 'answer', 'metadata': {'exemplar_prefix'}}."""
    Q = extract_numbers(row["question"])
    if exemplar_prefix is None:
        exemplar_prefix = (row.get("metadata") or {}).get("exemplar_prefix", "")
    X = extract_numbers(exemplar_prefix)
    V = tuple(reference_milestones(solution))
    ctx = Q | X
    vstar = tuple(m for m in V if m.v not in ctx and abs(m.v) not in ctx)
    D0 = frozenset(extract_numbers(row["question"], derived=True) | frozenset(u_table))
    return Problem(str(row.get("problem_id", "")), str(row["answer"]), Q, X, D0, V, vstar,
                   len(vstar), question_unit_letters(row["question"]))


# ----------------------------------------------------------------------------------------------
# certify
# ----------------------------------------------------------------------------------------------

def grade(text: str, answer: str) -> bool:
    """P3 strict match; identical to hp_g0a_analyze.grade."""
    m = _STRICT.search(text)
    if m is None:
        return False
    a = m.group(1).replace("$", "").replace(",", "").strip().rstrip(".")
    g = answer.replace(",", "").replace("$", "").strip()
    try:
        return float(a) == float(g)
    except ValueError:
        return a == g


def answer_value(text: str) -> Optional[Fraction]:
    m = _STRICT.search(text)
    if m is None:
        return None
    a = m.group(1).replace("$", "").replace(",", "").strip().rstrip(".")
    try:
        return Fraction(a)
    except (ValueError, ZeroDivisionError):
        return None


def _pick_written(cands, u):
    for num, sign in cands:
        if written_matches(num, sign, u):
            return num, sign
    return cands[0]


class Cert(NamedTuple):
    E: bool                      # answer correct (P3 strict rule)
    g: Optional[float]           # planning-layer route progress; None if k == 0
    hits: int                    # |P ∩ V*|
    k: int
    n_eq: int                    # supported, non-degenerate equations
    n_ok: int                    # of which the written result equals the exact chain value
    derived: bool
    channel: str
    n_parsed: int                # all parsed equations, supported or not
    has_answer: bool
    n_loc: int = 0               # supported equations whose written result is correct for the
                                 # operands as the model wrote them (local execution)
    n_impl: int = 0              # operands accepted by the optional implicit-step variant

    @property
    def exec(self) -> Optional[float]:
        return self.n_ok / self.n_eq if self.n_eq else None


def _ast_key(ast):
    """Structure and literals of an expression as written (for the verbatim-repeat rule)."""
    if ast[0] == "n":
        return ("n", ast[1].raw, ast[1].pct)
    if ast[0] == "u":
        return ("u", _ast_key(ast[1]))
    return ("b", ast[1], _ast_key(ast[2]), _ast_key(ast[3]))


def certify(y: str, prob: Problem, interface: str = "text", trace: Optional[list] = None,
            max_steps: Optional[int] = None, implicit: bool = False) -> Cert:
    """PLAN_v6 4.2. interface='calc' (4.8): only <<e=...>> expressions are steps and the
    environment executes them, so the returned value is the exact one (no execution layer).
    max_steps (default None = no limit): robustness variant that stops after that many counted
    steps; the registered reading uses the default.
    implicit (default False): variant for the human-baseline decision only. An operand that is
    not available is accepted when it is one binary operation (+ - * /) on two available values
    (a mentally computed intermediate: 'Kael brought 10 apples and 4 oranges', then
    '5 + 8 + 10 + 4 = 27'). Such an operand is support only: it enters neither P nor D."""
    y = cut_sample(y)
    m = _STRICT.search(y)
    body = y if m is None else y[:m.start()]         # steps after the first answer line are ignored
    calc = interface == "calc"
    D0 = prob.D0
    D = set()
    W: Dict[Fraction, Fraction] = {}
    P = set()
    C = set()                                        # written results of supported correct steps
    RX: Dict[Fraction, Fraction] = {}                # rounded correct written result -> exact value
    n_eq = n_ok = n_loc = 0
    n_impl = [0]

    def implied(v: Fraction) -> bool:
        for a in D0 | D:
            if (v - a) in D0 or (v - a) in D or (a - v) in D0 or (a - v) in D:
                return True
            if a != 0 and ((v / a) in D0 or (v / a) in D):
                return True
            if v != 0 and ((a / v) in D0 or (a / v) in D):
                return True
        return False

    def resolve(num: Num):
        v = num.v
        if num.pct:
            if v in W:
                return W[v]
            r = num.raw
            if r in W:
                return W[r] / 100
            if v in D0 or v in D or r in D0 or r in D:
                return v
            return None
        if v in W:
            return W[v]
        if v in D0 or v in D:
            return v
        if implicit and implied(v):
            n_impl[0] += 1
            return v
        return None

    def resolve_exact(num: Num):
        # the same as resolve, except that a written result that was a correct rounding
        # ('1000/3 = 333.33') stands for the exact value it rounds
        if not num.pct and num.v in RX and num.v not in W:
            return RX[num.v]
        return resolve(num)

    steps = parse_steps(body, calc_only=calc, unit_letters=prob.unit_letters)
    seen = set()                                     # keys of the steps counted so far
    n_counted = 0
    for st in steps:
        if max_steps is not None and n_counted >= max_steps:
            break
        # A verbatim repeat of a step that was already counted (same expression as written,
        # same written result) is not a new planning act: it is skipped entirely. Without this
        # rule a looping sample that repeats a wrong line ('41 + 40 = 41') is re-evaluated with
        # the substituted value every time and sweeps an arithmetic or geometric progression
        # through P.
        try:
            key = (_ast_key(st.ast), None if st.alt is None else _ast_key(st.alt),
                   tuple((sg, nm.raw, nm.pct, nm.dec) for nm, sg in st.written))
            n_leaves = len(leaves(st.ast))
        except RecursionError:
            n_leaves = _MAX_LEAVES + 1
        if n_leaves > _MAX_LEAVES:
            if trace is not None:
                trace.append((st, "overflow", None))
            continue                                 # a runaway expression: no step
        if key in seen:
            if trace is not None:
                trace.append((st, "repeat", None))
            continue
        used = st.ast
        try:
            try:
                u = evaluate(st.ast, resolve)
            except Unsupported:
                if st.alt is None:
                    raise
                used = st.alt
                u = evaluate(st.alt, resolve)
        except Unsupported:
            if trace is not None:
                trace.append((st, "unsupported", None))
            continue
        except Degenerate:
            if trace is not None:
                trace.append((st, "degenerate", None))
            continue
        except ZeroDivisionError:
            if trace is not None:
                trace.append((st, "zero-division", None))
            continue
        if u.numerator.bit_length() > _MAX_BITS or u.denominator.bit_length() > _MAX_BITS:
            if trace is not None:
                trace.append((st, "overflow", None))
            continue                                 # runaway value (a degenerate loop): no step
        P.add(u)
        D.add(u)
        n_eq += 1
        n_counted += 1
        seen.add(key)
        # second, exact reading of a step that uses a rounded written result: P gets the value
        # of the exact chain as well ('333.33 x 12' is 3999.96 as written and 4000 exactly)
        u_x = None
        if RX and any((not lf.pct) and lf.v in RX and lf.v not in W for lf in leaves(used)):
            try:
                u_x = evaluate(used, resolve_exact)
            except (Unsupported, Degenerate, ZeroDivisionError):
                u_x = None
            if u_x is not None and (u_x == u or u_x.numerator.bit_length() > _MAX_BITS
                                    or u_x.denominator.bit_length() > _MAX_BITS):
                u_x = None
            if u_x is not None:
                P.add(u_x)
                D.add(u_x)
        if calc:
            n_ok += 1
            n_loc += 1
            W.pop(u, None)
            C.add(u)
            if trace is not None:
                trace.append((st, "ok", u))
            continue
        try:
            u_loc = _plain_value(used)               # the same expression with operands as written
        except ZeroDivisionError:
            u_loc = None
        num, sign = _pick_written(st.written, u)
        ok = written_matches(num, sign, u)
        if not ok and u_x is not None:
            num_x, sign_x = _pick_written(st.written, u_x)
            if written_matches(num_x, sign_x, u_x):
                num, sign, ok, u = num_x, sign_x, True, u_x
        ok_loc = u_loc is not None and written_matches(num, sign, u_loc)
        if not ok and not ok_loc and u_loc is not None:
            num2, sign2 = _pick_written(st.written, u_loc)
            if written_matches(num2, sign2, u_loc):
                num, sign, ok_loc = num2, sign2, True
        v = sign * num.v
        if not ok and not ok_loc and not st.definite:
            n_eq -= 1                                # planning layer only: no written result
            if trace is not None:
                trace.append((st, "plan-only", u))
            continue
        n_loc += ok_loc
        if ok:
            n_ok += 1
            W.pop(v, None)
            D.add(v)
            C.add(v)
            if not num.pct:
                exact = u_x if (u_x is not None and written_matches(num, sign, u_x)) else u
                if exact != v:
                    RX[v] = exact                    # a correct rounding of the exact value
                else:
                    RX.pop(v, None)
            if num.pct:
                W.pop(sign * num.raw, None)
                D.add(sign * num.raw)
                C.add(sign * num.raw)
            if trace is not None:
                trace.append((st, "ok", u))
        else:
            # A wrong written result that merely repeats one of the step's own operands
            # ('8 + 8 = 8', '$25 + $25 = $25') is an echo, not a computed value: it does not
            # rebind that number. The step counts (P, D, n_eq) and is an execution error.
            echo = any(lf.v == v or (num.pct and lf.pct and lf.raw == sign * num.raw)
                       for lf in leaves(used))
            if not echo:
                W[v] = u
                if num.pct:
                    W[sign * num.raw] = u * 100
            if trace is not None:
                trace.append((st, "slip", u))

    E = grade(y, prob.gold)
    a = answer_value(y)
    derived = a is not None and a in C
    hits = sum(1 for ms in prob.vstar if milestone_hit(ms, P))
    k = prob.k
    if E and derived:
        channel = "ref" if hits == k else "alt"
    elif E:
        channel = "unsup"
    else:
        channel = "none"
    return Cert(E, (hits / k) if k else None, hits, k, n_eq, n_ok, derived, channel,
                len(steps), m is not None, n_loc, n_impl[0])


# ----------------------------------------------------------------------------------------------
# Aggregation
# ----------------------------------------------------------------------------------------------

def smooth(x: float, n: int) -> float:
    return (x * n + 0.5) / (n + 1)


def smoothed_logit(x: float, n: int) -> float:
    p = smooth(x, n)
    return math.log(p / (1.0 - p))


def aggregate(certs: Iterable[Cert]) -> Optional[dict]:
    """Readings of one (checkpoint, problem) cell from its n samples; None if k == 0 or n == 0.
    A sample without any parsable step has g = 0 and enters the mean."""
    certs = list(certs)
    n = len(certs)
    if n == 0 or certs[0].k == 0:
        return None
    n_eq = sum(c.n_eq for c in certs)
    n_ok = sum(c.n_ok for c in certs)
    n_loc = sum(c.n_loc for c in certs)
    out = {
        "n": n,
        "k": certs[0].k,
        "G": sum(c.g for c in certs) / n,
        "acc": sum(c.E for c in certs) / n,
        "p_ref": sum(c.channel == "ref" for c in certs) / n,
        "p_alt": sum(c.channel == "alt" for c in certs) / n,
        "p_der": sum(c.E and c.derived for c in certs) / n,
        "p_unsup": sum(c.channel == "unsup" for c in certs) / n,
        "n_eq": n_eq,
        "n_ok": n_ok,
        "n_loc": n_loc,
        "exec": (n_ok / n_eq) if n_eq else None,
        "exec_local": (n_loc / n_eq) if n_eq else None,
    }
    for key in ("G", "acc", "p_ref", "p_der", "p_unsup"):
        out["logit_" + key] = smoothed_logit(out[key], n)
    return out


def certify_task(args) -> tuple:
    """Top-level worker for multiprocessing: (key, text, Problem[, interface]) -> (key, Cert)."""
    key, text, prob = args[0], args[1], args[2]
    return key, certify(text, prob, *(args[3:4]))
