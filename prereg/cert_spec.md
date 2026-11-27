# Route certificate v1 — specification (to be frozen verbatim by the preregistration)

- Implementation: `routeprog/src/rp_cert.py`, `CERT_VERSION = "rp-cert-1.1"` (v1.0 plus the
  changes 16–27 of section 14, made by the adversarial review of 2026-11-27). The sha256 of the
  module is recorded in section 15 (the preregistration freezes the hash it finds on disk at
  freeze time). v1.0 (sha256 `23e1e49d…c1fd40`) is kept as
  `routeprog/s0/cert-review/rp_cert_v1_0_23e1e49d.py` for comparison.
- Tests: `routeprog/tests/test_cert.py` (56 tests).
- Scope: PLAN_v6 §4.1–4.3 and §4.8. Purely programmatic: no model, no judge, no teacher.
  Python ≥ 3.9, standard library only (exact arithmetic with `fractions.Fraction`).
- Status: **v1 candidate, not yet frozen.** The human baseline of PLAN_v6 §6.1 (miss ≤ 0.10,
  false ≤ 0.05 on the ≈250 correct O_b samples) has not been run. Section 14 lists every change
  made after looking at real samples; section 11 lists the points where this document makes the
  PLAN_v6 pseudo-code more precise and that the preregistration must confirm.

All numbers are exact rationals. "Number as written" below means a literal together with its
written number of decimals `dec` (`12.50` has `dec = 2`, `7` has `dec = 0`).

---

## 1 Text conventions

1. **Cut.** A sample `y` is cut at the first occurrence of any P3 stop string
   `"Question:"`, `"</s>"`, `"<|im_end|>"` (the stop strings of `hintprop/src/g0_sample.py`,
   `P3_STOPS`; stored G0a paths are already cut there, the cut is repeated so that the certificate
   is idempotent on raw generations).
2. **Answer.** The P3 strict rule, copied verbatim from `hp_g0a_analyze.grade`: the first match of
   `####\s*(-?[$0-9.,]+)` in the cut text; `$`, `,` are removed, a trailing `.` is stripped;
   `E = [float(a) == float(gold)]` (string equality if either is not a float). `a` as an exact
   rational is used for `derived`; if it does not parse, `derived = False`.
3. **Body.** Steps are parsed only from the text **before the first answer match**. Equations
   written after the first `#### n` cannot have produced the graded answer and are ignored.
4. A line that starts (after spaces) with `=` continues the equation chain of the previous
   non-empty line; the two are joined with one space before parsing. Otherwise equations never
   span lines.

## 2 Number tokens (one lexer for Q, X and the model text)

The same lexer reads the question, the exemplar prefix and the model text. It has two modes:
`q` (context texts; every number word counts, nothing is an operator) and `y` (model text and
annotation bodies).

Lexical numbers
- digits with optional thousands groups and decimals: `\d{1,3}(,\d{3})+(?!\d)` or `\d+`, then
  optional `.\d+`; or `.\d+`. A comma that is not a thousands separator ends the number
  (`0,25` is `0`, `,`, `25`). Literals longer than 18 characters are not numbers.
- a number glued to a preceding letter (`B12`, `x2`) is a label: ignored in `q`, a break token in
  `y`. Exception: `10x6` (digit, `x`, digit) is a product.
- a number glued to following letters: an ordinal suffix (`3rd`, `20th`) is the integer in `q`
  and a break token in `y`; a single letter (`2x`, `5g`, `4s`) is the number in `q` and a break
  token in `y` (algebra); two or more letters (`5kg`, `10am`) are a number followed by a unit
  word. `2000x 10` (an `x` followed by spaces and a digit, `$` or `.`) is a product.
- mixed number `w a/b` (single space, `0 < a < b`): value `w + a/b`.
- vulgar fraction characters ½ ¼ ¾ ⅓ ⅔ ⅕ ⅛.
- a currency sign (`$`, `€`, `£`, `¥`) before a number is skipped; one glued after a number
  (`5$`, `1500€`) is skipped as well. A sign is never part of a number (it is an operator).
- **unit letters declared by the question** (v1.1): a single letter that the question itself
  glues to a number as a unit (`40g`, `5m`; regex
  `(?<![\w.,])\d[\d,]*(?:\.\d+)?([A-Za-z])(?![A-Za-z0-9])`, never `x`/`X`) is a unit in the
  model text of that problem: `40g * 2 = 80g` is `40 * 2 = 80`. Every other glued single letter
  stays a break token (algebra). `Problem.unit_letters` holds the set.
- an invalid mixed number (`6 6/2`, numerator ≥ denominator) is two numbers, not a break token.
- `**` (markdown emphasis, power) is punctuation, never a multiplication sign.

Percentages. A number followed by `%`, `percent` or `per cent` is a percentage `p%` with value
`p/100` and raw value `p`.

Word numbers
- cardinals `zero … nineteen`, tens, compounds (`twenty-five`, `twenty five`,
  `two hundred and fifty`, `three thousand five hundred`), `a/an hundred|thousand|million`,
  `dozen` / `a dozen` (12).
- a number followed by `hundred|thousand|million|billion` is multiplied by the scale.
  A number followed by `dozen` is multiplied by 12 in `q`; in `y` it is the number with the unit
  word *dozen* (`84/12 = 7 dozen` writes 7).
- fraction words: `half`, `halves`, `quarter` → 1/2, 1/2, 1/4; `a third`, `a fifth`, … and
  plurals `thirds … hundredths` → 1/n; with a cardinal or digit numerator (`two thirds`,
  `two-thirds`, `3 quarters`, `one fifth`) → m/n; `N and a half|quarter|third` → N + 1/n.
- multiplier words: `twice`, `double(s|d)` → 2; `triple(s|d)`, `thrice` → 3; `quadruple(s|d)` → 4.
- `q` only: singular `third … twelfth, twentieth, hundredth` without `a/an/one` before them are
  ordinals and give the integer n (plus 1/n if `of` follows); `couple`, `pair` → 2.
  `first` and `second` are never numbers (too often not a quantity).
- `y` only: a fraction word is a number only when directly followed by `of` and an operand
  (`half of 48`); a multiplier word only when directly followed by an operand (`twice 24`);
  otherwise they are break tokens. Ordinal words are break tokens.

## 3 Q(x), X(x), U

**Q(x)** is the set of values of all number tokens of the question (mode `q`), plus, per token:

| written | contributes | reason |
|---|---|---|
| `p%` | `p` and `p/100` | both are copies of the stated quantity: models and references write `20/100 * 50`, `0.2 * 50` and `20% of 50` interchangeably; neither form is a planned value |
| `a/b` (slash, no spaces) | `a`, `b`, `a/b` | `30 * 1/4` is parsed as a product and a quotient of the parts |
| `w a/b`, `N and a half` | the total and its parts | same |
| fraction word m/n | `m/n`, `m`, `n` (`half` → 1/2, 1, 2) | `48 / 2` and `48 * 1/2` are the same reading of "half" |
| `n cents` | `n` and `n/100` | dollars and cents are both direct readings |
| `N thousand`, `N dozen` | product, `N`, the scale | |
| `half a dozen` | additionally 6 | |
| `a <unit> and a half` | additionally 3/2 | |

Signs are dropped. Clock times `H:MM` contribute `H` and `MM` as integers (the colon is plain
punctuation); no duration is computed from them.

**Q⁺(x)** = Q(x) plus the complements of every percentage in the question: `1 + p/100`,
`100 + p`, and for `p < 100` also `1 − p/100`, `100 − p`. Q⁺ is used only as operand support
(D); it is **not** used to remove milestones from V*. Reason: "30% off" states the multiplier
0.7 as directly as it states 0.3, so `50 * 0.7` is a supported step, while a milestone equal to
`100 − p` that the reference computes is still something the model has to plan.

**X(x)** is the set produced by the same extractor on the 5-shot exemplar prefix (questions,
worked answers and their annotations). X is never in D.

**U** (unit constants; operands only):

| constant | meaning | supported reference steps that need it (of 256 problems) | problems | references that stop certifying if it is dropped |
|---|---|---|---|---|
| 100 | per cent | 16 | 12 | 7 |
| 1/100 | per cent, as GSM8K annotations write it (`*.01`) | 3 | 3 | 0 |
| 2 | half / double / pair / both / weekend | 16 | 10 | 7 |
| 7 | days per week | 8 | 8 | 7 |
| 12 | months per year, dozen | 7 | 7 | 5 |
| 60 | minutes per hour, seconds per minute | 3 | 3 | 1 |
| 1 | the whole (`1 − 1/3`), one more / one less | 5 | 5 | 1 |
| 4 | weeks per month | 3 (1 as weeks/month) | 3 | 3 |
| 52 | weeks per year | 1 | 1 | 1 |
| 365 | days per year | 1 | 1 | 1 |
| 30 | days per month | 1 | 1 | 1 |

"Need" = the constant is a literal operand of a supported reference step and is available neither
from Q nor from an earlier result (`s0/cert/u_table_measure.py`, output
`s0/cert/u_table_measure.json`; measured on reference solutions only, never on model samples).
Inclusion rule: a standard unit conversion, the percent base or the unit itself, **and** needed by
at least one supported reference step. Candidates rejected by the rule: 24 (0 steps), 1000
(0), 0.5 (0; `half` in the question already gives 1/2), 10 (0), 3 (1 step, an unstated count, not
a conversion), 5 (2 steps, "weekdays", a count rather than a conversion).

`D0(x) = Q⁺(x) ∪ U`.

## 4 V(x), V*(x), k(x)

- **V(x)**: the results `v` of the reference's calculator annotations `<<e=v>>`
  (regex `<<([^<>]*)=([^<>=]+)>>`), normalised as `hp_g0a_analyze.norm_num` (`$`, `,` removed,
  trailing `.` stripped), de-duplicated by value, in order. On the 256 P3 problems V equals
  `hp_g0a_analyze.milestones` on every problem (tested).
- Each milestone keeps its written number of decimals `d` and a flag `rounded`: the annotation's
  own expression, evaluated exactly with its literals, differs from `v`.
- **Fallback** (a reference without any annotation, as GSM-Symbolic instances may be): the
  written results of the reference's explicit, non-degenerate equations as parsed by section 6.
  4 of the 256 P3 references have no annotation.
- **V*(x) = V(x) \ (Q(x) ∪ X(x))** (exact equality, sign ignored). **U is not removed.**
  Reasons: (i) a U value is not printed anywhere in the prompt, so reaching it is the model's own
  planning; (ii) a value can only enter P as the exact result of a supported, non-degenerate
  equation, so a constant cannot be "copied" into P; (iii) removing U would delete 35 of 482
  milestones and raise the number of k = 0 problems from 33 to 44.
- **k(x) = |V*(x)|**; problems with k = 0 are excluded from every readout.
- P3 256: k = 0 on 33 problems; k = 1…7 on 76, 81, 38, 16, 7, 4, 1 problems; mean k (k > 0) 2.16.

## 5 Expressions

Grammar (tokens of mode `y`):

```
expr   := term (('+' | '-') term)*
term   := factor (('*' | '/') factor | OF atom | PER atom | atom_after_multiplier_word)*
factor := ['-'] atom                # unary minus only at the start of an expression or after * /
atom   := ['$'] NUMBER units | '(' expr ')' units
units  := up to 6 unit words
```

- Operators: `+`, `-` `−` `–`, `*` `×` `x`/`X`, `/` `÷`; word operators `times`, `plus`,
  `minus`, `multiplied by`, `divided by` (only when an operand follows). `x` is a product only
  between an operand (or its unit words) and an operand.
- `OF`: `of` directly after a fraction-like operand (a percentage, a fraction word, a literal
  `a/b`, or a number in (0, 1)) with no unit word in between, followed by a number: product.
  If no number follows (`3/4 of the class`, `20% of the students`) the expression **ends** at
  `of`; the phrase is not a unit, so such a fragment cannot be the left side of an equality
  (v1.1; v1.0 read `3/4 of the class is 15` as the equation `3/4 = 15` and bound 15 to 3/4).
  After any other operand `of` starts a unit phrase (`2 of the bags * 5`).
- `PER`: `per` followed by a number: quotient (`60 miles per 2 hours`).
- A multiplier word directly followed by an operand is a product (`twice 24`).
- A hyphen or slash glued to a letter is not an operator (`30-minute`, `$600/month`).
- Unit words: alphabetic words of ≥ 2 letters (or `a`) after a number or `)`, at most 6, not in
  the stop list (`and or but so then thus hence therefore is are was were be equals equal has
  have had if that which who when while because since than it he she they we you there will
  would can could should must do does did not no times plus minus divided multiplied makes gives
  leaves twice double triple thrice half`). They carry no value.
- Standard precedence, left associative, exact rational arithmetic. No exponentiation.
- Percent idiom: `a ± p%` where the right operand is a percentage literal and the left operand is
  not a percentage (nor a sum of percentages) evaluates to `a · (1 ± p/100)` (`180 − 30%`,
  `$800 + 10%`). `50% + 25%` stays a sum.
- A percentage as an operand has the value `p/100`.

**Degenerate operations.** An operation with an identity element — `x + 0`, `0 + x`, `x − 0`,
`x · 1`, `1 · x`, `x / 1` — anywhere in the expression makes the whole equation degenerate: it
is skipped entirely (nothing is added to P, D, W, n_eq, n_ok). Two exceptions that are real
operations: `x · 1/c` (parsed as `(x·1)/c`, evaluated as the fraction `1/c` of `x`) and a factor
written as `100%` (conversion to a percentage). An "equation" without any binary operation
(`5 = 5`, `x = 40`, `<<40=40>>`) is not a step at all.

## 6 parse_steps(y)

Steps are returned in order of appearance. A step has an expression, one or two candidate
written results, and optionally a second reading of its expression.

1. **Annotations** `<<e=v>>`: a step if `e` (text before the first `=`) parses completely as an
   expression with at least one binary operation and `v` (text after the last `=`) is a single
   number (optionally `$`, `%`, unit words). Otherwise the annotation is ignored.
2. **Plain equations.** Annotations are removed from the line; equality tokens are `=` (`==`,
   `≈`) and the words `is`, `equals`, `is equal to`. For an equality with left segment S and
   right segment S′:
   - the left expression is S if S lies between two equalities and parses completely (chain
     link), else the longest suffix of S that parses completely; it needs ≥ 1 binary operation;
   - the right side is S′ if it parses completely, else its longest parsable prefix;
   - **left guard** (truncated expressions are rejected): the token before the left expression
     must not be a number, `$`, a closing parenthesis (except a list marker at the start of the
     line: `1) `, `(1) `, `a) `, `(a) `), an operator (except a bullet `- ` or `* ` at the start
     of the line, or a dash that follows a word), a glued break token, a single letter other than
     `a`/`I`, or a decimal comma/point/colon glued between two numbers (`3,5 + 2`). An opening
     parenthesis before the expression is allowed when the expression that starts at the
     parenthesis itself does not parse (`She has 13 left (16 - 3 = 13)`), unless the parenthesis
     follows a number, a `)`, a break token or a glued word (`2(…`, `f(…`);
   - **right guard**: the token after the right side must not be an operator (except a dash
     followed by a word), a glued `(` or break token, a single letter directly after the number
     (`= 5 x`), or a glued `,` `.` `:` followed by a number;
   - a word equality (`is`, `equals`) requires the right side to be a single number.
3. **Written result.**
   - right side a single number → that number (definite);
   - right side an expression (a chain `a + b = c + d = e`) → candidates: the leading number of
     the right side (running calculation `5*4 = 20 + 3 = 23`) and the last segment of the fully
     linked chain if it is a single number (simplification `2*3 + 4*5 = 6 + 20 = 26`). The
     written result is the first candidate that matches (section 7) the exact value, else the
     first that matches the value with operands as written; if none matches, the step counts in
     the planning layer only (P and D get its value; it enters neither n_eq nor W).
     Every segment with an operation is itself the left side of the next equality.
4. **Annotation that directly follows an equality** (`… = <<e=v>>v`, `… = $<<e=v>>v`): one step,
   not two. Its written result is the annotation's `v`; its expression is the annotation body
   `e`; if `e` is not supported (section 8), the plain left side is used instead
   (`$12 + $3 x 5 + $1.50 x 4 = <<12+15+6=33>>33`).
5. Conservative choices: algebra (`2x + 3 = 7`, `4s + 16 = 2s + 32`), decimal commas, glued
   letters, implicit multiplication `2(3 + 4)`, `a of b` with an integer `a`, results written as
   a fraction (`= 1/4`) and prose between operands are **not** parsed.

Word forms covered: `half of a is v`, `two thirds of a is v`, `p percent of b is v`,
`p% of b = v`, `a times b is v`, `a plus/minus b is v`, `a divided by b is v`,
`a multiplied by b equals v`, `twice a is v`, `a per b = v`, cardinal words as operands
(`three times five is fifteen`).

## 7 Value matching

- A written number `v` with `d` written decimals **matches** an exact value `u` iff
  `v = u` or `|v − u| ≤ ½·10^(−d)` (u rounded to d decimals, ties in either direction).
  A written percentage `p%` matches if `p/100` matches `u` with `d + 2` decimals, or `p` matches
  `u` with `d` decimals (`100 − 20 = 80%`).
- A milestone `m` (written decimals `d_m`) is **hit** by `u ∈ P` iff `u = m`, or the reference
  itself rounded this value (`rounded`) and `|u − m| ≤ ½·10^(−d_m)`.
  (No reference among the 256 rounds an annotation; the tolerance exists for other problem
  sets. A milestone the reference did not round must be met exactly, so that a non-integer
  planned value cannot hit an integer milestone.)
- Operand membership (`x ∈ D`, `x ∈ W`) is exact equality of values (`7.50 = 7.5`).

## 8 certify(y, x)

```
y    ← cut(y);  body ← y before the first answer match
D0   ← Q⁺(x) ∪ U;  D ← ∅;  W ← {};  P ← ∅;  C ← ∅;  n_eq = n_ok = n_loc = 0
for step in parse_steps(body):
    skip the step if it is a verbatim repeat of a step already counted      # v1.1, see below
    resolve(operand o):                       # o is a literal of the expression
        if o ∈ W: return W[o]                 # an earlier wrong written result → its exact value
        if o ∈ D0 ∪ D: return o
        unsupported
        # a percentage p%: looked up as p/100, then as p (W[p]/100; supported if p ∈ D0 ∪ D)
    u ← exact value of the step's expression with resolved operands
        (annotation body first; if unsupported and a plain left side exists, the plain left side)
    skip the step if: an operand is unsupported | the expression is degenerate | division by zero
                      | numerator or denominator of u exceeds 96 bits
    P ← P ∪ {u};  D ← D ∪ {u};  n_eq += 1
    u_loc ← value of the same expression with operands as written (no substitution)
    v ← written result (section 6.3)
    if v matches u:      n_ok += 1;  C ← C ∪ {v};  D ← D ∪ {v};  delete W[v]
    else if v is not one of the step's own operands as written:   W[v] ← u      # v1.1, see below
    if v matches u_loc:  n_loc += 1
a ← answer;  E ← grade(y, gold)
hits ← #{m ∈ V*(x) : m is hit by P};   g ← hits / k
exec ← n_ok / n_eq (undefined if n_eq = 0);   exec_local ← n_loc / n_eq
derived ← [a ∈ C]
channel ← ref   if E and derived and hits = k
          alt   if E and derived and hits < k
          unsup if E and not derived
          none  otherwise
```

- For a written percentage `p%` both `p/100` and `p` are entered into C and D (or into W as
  `u` and `100·u`).
- A written result that matches by rounding (`10/3 = 3.33`) is a correct execution: later
  occurrences of `3.33` are used as written (so a reference-style rounded chain reproduces the
  reference's later values); the exact `10/3` is in P and D as well.
- **Exact reading of a rounded result (v1.1).** A correct written result `v` that differs from
  the exact value `u` it rounds is remembered (`RX[v] = u`; percentages excluded; forgotten when
  `v` is later written as an exact or wrong result). A later step with such an operand is
  evaluated twice: as written (`u`, as before) and with the exact value (`u_x`). Both values
  enter P and D; the written result is correct if it matches either. Reason: the planning layer
  is the exact chain; in v1.0 `1000/3 = 333.33`, `333.33 x 12 = 4000` put 3999.96 into P and
  missed the milestone 4000 although the plan is the reference's.
- **Runaway guard (v1.1).** An expression with more than 64 operands is not a step; a line whose
  parse exceeds the interpreter's recursion limit (hundreds of nested parentheses) yields no
  step. v1.0 raised `RecursionError` on such input.
- **Implicit-step variant** `certify(..., implicit=True)` (default `False`; not part of the
  registered reading). An operand that is not available is accepted when it is one binary
  operation (+ − × ÷) on two values of D0 ∪ D; it is support only (it enters neither P nor D,
  so the depth is exactly one). `Cert.n_impl` counts such operands. It exists so that the human
  baseline can be scored under both variants: the main cause of missed certification is an
  intermediate computed mentally and only stated (section 12).
- The values of unsupported, degenerate or skipped equations enter neither D nor W: an equation
  built on them is unsupported.
- X(x) is not in D: an equation that uses an exemplar number (not also in Q⁺ ∪ U) is unsupported,
  so a correct answer obtained from it is `unsup`.
- **Verbatim repeat (v1.1).** A step is a repeat when a step already *counted* (supported,
  non-degenerate, not skipped) has the same expression as written (same structure, same
  literals, same second reading if any) and the same written result candidates. A repeat is
  skipped entirely: nothing is added to P, D, W, C, n_eq, n_ok. A step that was unsupported
  when first written is not "counted", so it is evaluated when it reappears with support.
  The rule applies under both interfaces (the same calculator call twice is one step).
- **Echo (v1.1).** A wrong written result that equals one of the step's own operands as written
  (`8 + 8 = 8`, `$25 + $25 = $25`, `3 years * 21 = 21`) does not rebind that number: no W entry.
  The step still counts in the planning layer (P, D), in n_eq, and as an execution error.
- Reason for both rules (they change g on looping samples, so the reason is recorded here):
  in v1.0 a looping sample that repeats one wrong line was re-evaluated with the substituted
  value on every repetition and swept a progression through P that the model never planned.
  Observed on O_b: `8 + 8 = 8` ×9 gave P = {16, 32, …, 4096}; `$41 + $40 = $41` ×28 gave
  120, 160, …, 1200 and hit the milestone 600; `$25 + $25 + $25 = $25` then `$25 + $25 = $25`
  gave 75, 150, 300, … and hit 150. Under the calculator interface, to which the planning layer
  is meant to be isomorphic, the same call returns the same value every time; the two rules
  restore that. They do not touch a sample without repeated or echoing lines.
- `certify(..., max_steps=n)` (default `None`, no limit) stops after n counted steps. It exists
  only for a robustness variant; the registered reading uses the default.

## 9 Aggregation (per checkpoint × problem, k > 0, n samples)

`G` = mean of g over all n samples (a sample without any supported step has g = 0);
`acc` = mean E; `p_ref`, `p_alt`, `p_unsup` = channel shares; `p_der` = share of `E ∧ derived`
(= p_ref + p_alt = acc − p_unsup); `exec` = Σ n_ok / Σ n_eq and `exec_local` = Σ n_loc / Σ n_eq,
pooled over the n samples (undefined if Σ n_eq = 0); since v1.1 a verbatim repeated equation
counts once per sample in n_eq, n_ok and n_loc. Smoothing before any logit:
`(x·n + 0.5)/(n + 1)`; `rp_cert.aggregate` returns `logit_G`, `logit_acc`, `logit_p_ref`,
`logit_p_der`, `logit_p_unsup`. Checkpoint-level readings are means over problems (or templates).

Cost: ≈ 0.3–0.5 ms per sample on one core (≈ 1–1.5 core-hours per 10^7 samples);
`rp_cert.certify_task` is a picklable worker for `multiprocessing`; `Problem` objects are built
once per problem.

## 10 Calculator interface (PLAN_v6 §4.8)

`certify(y, x, interface="calc")`: only annotation bodies `<<e=` are steps; the environment
executes them, so the returned value is the exact `u` (`v := u`, C gets `u`, no execution
layer: `exec` is not reported). g, derived and channel are defined exactly as above; `unsup`
means "correct answer that is not a returned value of a supported call". The planning-layer
reading is the same quantity under both interfaces.

## 11 Points where this specification makes PLAN_v6 §4.2 more precise (to confirm at freeze)

1. **Execution layer.** The pseudo-code's `n_ok += [v == u]` compares the written result with the
   exact value of the *chain*; after one slip every later step that uses the wrong value counts
   as wrong although its own arithmetic is right. `exec` keeps the pseudo-code's definition
   (and `derived` depends on it); `exec_local` (written result correct for the operands as
   written) is reported next to it. Which of the two is the E4 manipulation check must be
   chosen before E4.
2. **Rounded correct results are not replaced.** `W[v] ← u` is applied only when `v` does not
   match `u`; a rounded but correct `v` stays usable as written.
3. **W has priority over Q** when a wrongly written result collides with a question number
   (pseudo-code order kept).
4. **`derived`** uses C (written results of supported steps that match the exact chain value).
   An answer equal to the exact value of a slipped equation is not derived.
5. **V* does not remove U**; percentage complements widen D but not Q (section 3, 4).
6. **Steps after the first answer line are ignored**; lines starting with `=` are joined.
7. **Degenerate guard** and its two exceptions (section 5).
8. **Percent idiom** `a ± p%` (section 5) and the two-reading rule for `= <<e=v>>` (section 6.4).
9. **Chains**: candidate written results and the planning-only fallback (section 6.3).
10. **Verbatim repeats and operand echoes** (section 8) are departures from the pseudo-code,
    which re-evaluates every repeated line. They change g, n_eq and exec on looping samples only.
11. **A rounded correct result stands for itself and for the exact value** (section 8).
12. **U** was measured on the 256 P3 references only. A re-measurement on the GSM8K training
    references (no test contact) before the freeze would put 24, 30, 4, 52, 365 on firmer ground.

## 12 Reference self-test and known limits

Reference continuation `" " + solution + "\n#### " + answer_line` (`common.continuation`):

| | k > 0 problems | certified `ref` with g = 1 | share |
|---|---|---|---|
| annotations kept | 223 | 211 | 0.946 |
| annotations stripped | 223 | 208 | 0.933 |

(v1.0: 210 and 207; problem 43, `60g * 4/5`, certifies since the question declares the unit
letter `g`.)

**The 0.99 target of the work order is not met.** The 12 failing references do not write a
supported arithmetic chain: algebra or back-solving (33, 37, 141, 167, 214, 244), an unstated
count or constant (102: weekdays and meals; 150: 5280 feet per mile), prose inside the
equation (98), implicit multiplication (219:
`1/2 (68)`), a result rounded in prose (226: `33.333...%`), a typo (239: `30/100%1000`).
Stripped only: prose inside the equation (147, 198) and parenthetical labels (205:
`93 (average) * 5 (tests)`). None of them is a wrong certification; G and p_ref do not need the
reference text to certify (the milestones of these problems remain reachable by arithmetic).

Known sources of missed certification seen on real samples (development look, 1e23, 116 correct
samples: 85 ref, 19 alt, 12 unsup): an intermediate value computed mentally and only stated
("Kael brought 10 apples and 4 oranges", then `5 + 8 + 10 + 4 = 27`): 7 of the 12; the rest are
real slips or two errors cancelling. The human baseline decides whether this is within 0.10.
Known harshness: one sloppy equation (`$40 + 25% of $40 = $10`) poisons the later chain through
substitution (the plan's rule).

## 13 Development sanity run (not an official rate)

*The table below was produced with v1.0. Under v1.1 mean G changes by at most 0.0023 on any
tier, the channel shares do not change on O_b, and the equation counts and pooled exec of the
floor tiers change a great deal because repeated lines count once (section 16).*

O_b samples (P3 protocol, 2 per problem, 223 problems with k > 0 → 446 samples per tier), run on
the cluster (CPU partition) with `cluster/rp_cert_sanity.py`; output
`results/s0/cert/ob_sanity_v1.txt` (copy: `routeprog/s0/cert/ob_sanity_v1.txt`), module sha256
`23e1e49d40f601ec65563e4e25f720b2117f7fff061a05e563fab334d2c1fd40`.

| tier | mean G | acc | ref | alt | unsup | none | p_der | exec (pooled) | Σ n_eq | samples with ≥ 1 supported step |
|---|---|---|---|---|---|---|---|---|---|---|
| 3e18 | 0.0016 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0.550 | 211 | 0.047 |
| 9e18 | 0.0112 | 0.0045 | 0.0000 | 0.0000 | 0.0045 | 0.9955 | 0.0000 | 0.113 | 524 | 0.135 |
| 2e19 | 0.0056 | 0.0157 | 0.0000 | 0.0000 | 0.0157 | 0.9843 | 0.0000 | 0.058 | 139 | 0.105 |
| 3e19 | 0.0093 | 0.0179 | 0.0000 | 0.0000 | 0.0179 | 0.9821 | 0.0000 | 0.046 | 328 | 0.166 |
| 5e19 | 0.0137 | 0.0045 | 0.0000 | 0.0000 | 0.0045 | 0.9955 | 0.0000 | 0.601 | 381 | 0.202 |
| 9e19 | 0.0396 | 0.0067 | 0.0000 | 0.0000 | 0.0067 | 0.9933 | 0.0000 | 0.280 | 986 | 0.453 |
| 2e20 | 0.0348 | 0.0157 | 0.0000 | 0.0022 | 0.0135 | 0.9843 | 0.0022 | 0.135 | 384 | 0.536 |
| 3e20 | 0.0405 | 0.0112 | 0.0000 | 0.0000 | 0.0112 | 0.9888 | 0.0000 | 0.099 | 745 | 0.554 |
| 6e20 | 0.0630 | 0.0179 | 0.0022 | 0.0000 | 0.0157 | 0.9821 | 0.0022 | 0.246 | 838 | 0.794 |
| 1e21 | 0.0937 | 0.0157 | 0.0045 | 0.0045 | 0.0067 | 0.9843 | 0.0090 | 0.378 | 829 | 0.753 |
| 1e22 | 0.2000 | 0.0650 | 0.0381 | 0.0202 | 0.0067 | 0.9350 | 0.0583 | 0.619 | 1167 | 0.832 |
| 1e23 | 0.3930 | 0.2601 | 0.1906 | 0.0426 | 0.0269 | 0.7399 | 0.2332 | 0.766 | 1075 | 0.897 |

Reading: on the tiers whose accuracy is at the floor (≤ 1e21, acc ≤ 0.018) every correct answer
below 6e20 is `unsup` (one `alt` sample at 2e20 excepted), while mean G rises from 0.002 to 0.094. With 446 samples per tier these
are development numbers only; pooled exec on the floor tiers rests on few and repetitive
equations.

## 14 Changelog — changes made after looking at data

Changes 1–9 were made after looking at the **reference solutions** (no model samples), changes
10–15 after looking at **real O_b samples** (tiers 1e23, 1e22, 1e21, 3e20, 3e18). None of them
was tuned on a rate; each fixes a parse that is wrong on its face.

| # | change | reason |
|---|---|---|
| 1 | `x * 1/c` is not degenerate | `20*1/2=10` is "half of 20", not an identity |
| 2 | a factor written `100%` is not degenerate | `12/20 x 100% = 60%` converts to a percentage |
| 3 | `/` glued to a letter is a unit joiner | `$600/month * 12 months/year` |
| 4 | apostrophes belong to words | `that's 40*.25 = $10.00` failed on the single letter `s` |
| 5 | unit phrases up to 6 words, prepositions allowed | `2 hours every day x 7 days in a week = 14` |
| 6 | `N dozen` in model text is N with a unit | `84/12 = 7 dozen eggs` writes 7, not 84 |
| 7 | break tokens and `(` reject only when glued | `= 22 (taking …)`, `= 126 downloads in the third month` |
| 8 | `of` is a product only directly after the fraction | `$0.50 for sauce for a total of 2+1+1+.50` |
| 9 | chain candidates need a match, else planning only; `1/100` in U; `a <unit> and a half` → 3/2; Q⁺ complements | `14 * 1/2 = 14 / 2 = 7` mapped 14 to 7; `200*40*.01`; "a minute and a half"; `180 x 1.5` after "up 50%" |
| 10 | values beyond 96 bits are dropped | a sample repeating `30% of 30 = 30` made the substituted value grow doubly exponentially (the run hung) |
| 11 | `= <<e=v>>` is one step with two readings (annotation, else plain left side) | `$12 + $3 x 5 + $1.50 x 4 = <<12+15+6=33>>33`: the annotation holds unstated partial results, the left side is fully supported |
| 12 | lines starting with `=` continue the previous line | multi-line `= 25 - 1 - 5 - 2` / `= 25 - 8` / `= 17` |
| 13 | complements `100 ± p` in Q⁺ (not in Q) | `$100 x 70/100` after "30% discount"; keeping them out of Q restored 3 problems to k > 0 |
| 14 | percent idiom `a ± p%` | `180 - 30% = …` was read as 179.7 |
| 15 | `exec_local` added next to `exec` | a hand test showed that one slip marks every later, locally correct step as wrong under the chain definition |

Not changed although seen: mentally computed intermediates (no equation to certify),
substitution poisoning after a sloppy equation, results written as fractions (`= 1/4`).

### Changes 16–27: adversarial review (2026-11-27), `rp-cert-1.0` → `rp-cert-1.1`

Made after reading the code against this document and PLAN_v6 §4.2, and after reading about
370 real samples (about 110 from O_b over the 12 tiers, 264 from G32 and O16 at 6e20, 1e21,
1e22, 1e23 and seed variants, stratified over the channels) and about 300 equation-like lines
that yielded no step (section 16). Each change fixes a behaviour that is wrong on its
face; none was tuned on a rate. Every change has a regression test (`tests/test_cert.py`,
section 9 of the test file).

| # | change | kind | reason (observed case) |
|---|---|---|---|
| 16 | a wrong written result that echoes one of the step's own operands does not rebind it (no W entry) | false certification; **changes g on looping samples** | `8 + 8 = 8` ×9 put 16, 32, …, 4096 into P; `$25 + $25 + $25 = $25`, `$25 + $25 = $25` put 75, 150, 300, … and hit the milestone 150 |
| 17 | a verbatim repeat of a counted step is skipped | false certification; **changes g, n_eq, exec on looping samples** | `$41 + $40 = $41` ×28 gave 120, 160, …, 1200 and hit 600; a two-line cycle grows the same way. Pooled exec on the floor tiers was dominated by one repeated line (5e19: 0.60 → 0.13, 381 → 124 equations on O_b) |
| 18 | a fraction-like operand followed by `of` + words ends the expression and is not a unit phrase | false substitution | `3/4 of the class is 15 students` was the equation `3/4 = 15`: 15 was bound to 3/4 for the rest of the chain |
| 19 | a correct rounded result also stands for the exact value (second, exact reading) | missed hit | `1000/3 = 333.33`, `333.33 x 12 = 4000` (1e23, problem 145): P held 3999.96, the milestone 4000 was missed |
| 20 | `(` before an equation, list markers `1)`, `(1)`, `a)`, bullets `* `, markdown `**` | missed step | `(5 * 5 = 15) + (6 * 6 = 15) = 25`; `She has 13 left (16 - 3 = 13)` |
| 21 | currency signs `€ £ ¥` like `$`; a currency sign after the number | missed step | problem 165 is in euros: `€1500 + €1090 + … = €2000` was never parsed, on every sample of that problem |
| 22 | a single letter glued to a number is a unit when the question itself writes it so | missed step | problem 207 (`40g`): `40g * 2 = 80g`; reference 43 (`60g * 4/5`) now certifies |
| 23 | an invalid mixed number (`6 6/2`) is two numbers | missed step | `8-2=6 6/2=3` lost the first equation |
| 24 | more than 64 operands: no step; `RecursionError` caught per line | crash | `"(" * 600 + …` and a sum with ~1000 operands raised `RecursionError` (one such sample would stop a 10^7-sample job) |
| 25 | `certify(max_steps=)` | variant only | robustness reading for counting loops; default unchanged |
| 26 | `certify(implicit=)`, `Cert.n_impl` | variant only | lets the human baseline be scored with and without one-step mental intermediates; default unchanged |
| 27 | module docstring: standard library only | text | the module never used numpy |

Seen and deliberately **not** changed (they are properties of the definitions in PLAN_v6 §4.2,
or too rare to justify a rule; the human baseline decides):

- `derived` asks only that the answer be the written result of *some* supported correct
  equation, and V* contains the final answer value. So `ref`/`alt` can rest on an unrelated
  equation whose value coincides with the gold answer (`10 * 3 = 30` for gold 30;
  `30 * 1/2 = 15` for gold 15; `2 * 4 = 8` for gold 8). On the floor tiers most `ref` samples
  read were of this kind (section 16).
- Substitution lets two errors cancel: `18 * 5 = 45`, `90 + 45 = 180` is `ok` for the second
  step because 45 stands for 90. The route is the reference's and the answer is right; the
  chain definition of exec calls the second step correct, exec_local does not.
- The rounding tolerance at 0 decimals (± 0.5) accepts `20 + 1/4 + 10 = 30` and, after a
  substitution, `27/15 = 5` (81/15 = 5.4).
- Counting loops whose lines differ (`x = 20 - 1 = 19`, `x = 19 - 1 = 18`, …) still sweep a
  range of values. After change 17 hits first reached after the 12th counted step are below
  0.5 % of all hits on each of the seven G32 / O16 files read (section 16); `max_steps` gives the variant.
- An annotation with two equalities (`<<30000-10%=30000*.1=3000>>`) uses its first segment as
  the expression; 0.6 % of the annotations in O_b have this form.
- Mentally computed intermediates (the main cause of missed certification), a final step done
  in prose (`360 pieces, so it will take them 1 hour`), an answer given in another form than the
  derived value (`4/20 = 0.2 or 20%`, answer 20).
- `x = 5 + 3` without a written result is not a step; exponents (`1.1^5`) are not parsed.

## 15 Module hash

`routeprog/src/rp_cert.py`, `rp-cert-1.1`, sha256 at 2026-11-27 19:42 +08:
`78644a7fff3f04f2a393481f2b448aec04cd2389cb98dadc8b123895330b9f1d`
(cluster copy: same hash).
Any later edit must update this line; the preregistration freezes what it finds on disk.

## 16 Review readings under v1.1 (development numbers, not official rates)

Cluster, CPU partition (one decoding job and two certificate jobs);
scripts `cluster/rp_review_{dump,compare,sample,stats}.py|sh`; outputs in
the cluster results directory `results/s0/cert-review/` (`compare_r3.txt`,
`stats_r3.txt`, `changed_r3.jsonl`, `sample_r1.txt`, decoded texts `g32_texts/`, `o16_texts/`).
223 problems with k > 0; G32 has 32 samples per problem (7,136 per file), O16 has 16 (3,568),
O_b has 2 (446).

**v1.0 → v1.1 on the same samples.** Mean G moves by at most 0.0015 on any G32 / O16 file and
0.0023 on any O_b tier; `ref` + `alt` + `unsup` counts move by a handful of samples per file.
The number of counted equations drops by 5–30 % on the G32 / O16 files and by up to 88 % on
the O_b floor tiers (repeats).

| G32, original seed | mean G v1.0 | mean G v1.1 | acc | p_ref | p_der | p_unsup | Σ n_eq v1.0 → v1.1 | exec v1.1 | exec_local v1.1 |
|---|---|---|---|---|---|---|---|---|---|
| 6e20 | 0.0747 | 0.0749 | 0.0146 | 0.0013 | 0.0035 | 0.0111 | 14,097 → 11,040 | 0.221 | 0.248 |
| 1e21 | 0.0890 | 0.0891 | 0.0157 | 0.0029 | 0.0060 | 0.0097 | 13,550 → 11,374 | 0.352 | 0.378 |
| 1e22 | 0.1993 | 0.1993 | 0.0688 | 0.0362 | 0.0563 | 0.0125 | 21,716 → 18,251 | 0.638 | 0.704 |
| 1e23 | 0.3737 | 0.3752 | 0.2401 | 0.1670 | 0.2151 | 0.0249 | 17,536 → 16,719 | 0.798 | 0.843 |

Pooled exec on O_b, v1.0 → v1.1, in tier order 3e18 … 1e23: 0.550, 0.113, 0.058, 0.046, 0.601,
0.280, 0.135, 0.099, 0.246, 0.378, 0.619, 0.766 → 0.346, 0.155, 0.125, 0.080, 0.129, 0.061,
0.129, 0.111, 0.235, 0.370, 0.627, 0.763 (3e18 rests on 26 equations).

**Value-coincidence null.** Each sample is certified against the milestones of five other
problems (fixed shifts; foreign milestones that are in the sample's own Q ∪ X are dropped), its
own Q⁺ and U unchanged. It measures how often the planned values hit an arbitrary milestone set.

| file | mean G | null G | null / G |
|---|---|---|---|
| G32 6e20 (3 seeds) | 0.075, 0.088, 0.078 | 0.0064, 0.0093, 0.0089 | 0.09–0.11 |
| G32 1e21 (3 seeds) | 0.089, 0.105, 0.083 | 0.0077, 0.0092, 0.0073 | 0.09 |
| G32 1e22 (3 seeds) | 0.199, 0.213, 0.198 | 0.0140, 0.0115, 0.0113 | 0.05–0.07 |
| G32 1e23 | 0.375 | 0.0116 | 0.03 |
| O_b 3e19, 2e19 (446 samples each) | 0.0093, 0.0056 | 0.0029, 0.0011 | 0.31, 0.20 |

The null is a lower bound on coincidence (true milestones are functions of the problem's own
numbers, so a random combination of question numbers hits them more often than it hits foreign
ones). A recommendation for the preregistration: report this null next to G on every tier.

**Implicit-step variant** (`implicit=True`, not the registered reading). Correct samples that
leave `unsup`:

| file | correct samples | `unsup` default | `unsup` implicit | mean G default → implicit |
|---|---|---|---|---|
| G32 1e23 | 1,713 | 178 | 86 | 0.3752 → 0.3932 |
| G32 1e22 (orig) | 491 | 89 | 63 | 0.1993 → 0.2037 |
| G32 1e21 (orig) | 112 | 69 | 66 | 0.0891 → 0.0903 |
| G32 6e20 (orig) | 104 | 79 | 78 | 0.0749 → 0.0754 |

So about half of the `unsup` samples of the largest tier are one mental step away from a
supported chain, and almost none on the floor tiers.

**What the reading found** (about 370 samples; a development reading, not the human audit, so
no miss or false rate is stated):

- Parser errors found and fixed: changes 16–24.
- `none` samples with hits (about 110 read): the hitting step was in every case an equation
  with the reference's operands and operation, most of them with a wrong written result on the
  floor tiers (planning right, execution wrong). After changes 16–17 no hit read came from a
  loop.
- `ref` on the floor tiers (6e20, 1e21; 14 read): 6 rest on value coincidence (problems whose
  single milestone or gold answer is a small or question-related number: 52, 130, 143, 167),
  not on a solution; the other 8 follow the reference route (113, 224, 79, 69). `p_ref` on the floor tiers should not be
  read as "solved by the reference route" without the human audit.
- `alt` (about 45 read): at 1e22 / 1e23 nearly all are real other routes or routes that skip
  one milestone; on the floor tiers they are mostly one correct equation that happens to equal
  the gold answer (214: `2 * 4 = 8`; 233: `36 / 3 = 12`).
- `unsup` (about 75 read): at 1e22 / 1e23 the two large groups are a mentally computed
  intermediate (55, 85, 121, 122, 130, 170, 185, 193, 207, 220, 246) and real slips or
  sloppy notation (53, 58, 129, 170, 246); on the floor tiers nearly all are true `unsup`
  (wrong arithmetic that lands on the gold answer, or a bare answer).
