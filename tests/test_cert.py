"""Tests of the route certificate (routeprog/src/rp_cert.py).

Run:  /usr/bin/python3 -m pytest -q routeprog/tests/test_cert.py ; echo rc=$?
or    /usr/bin/python3 routeprog/tests/test_cert.py            (plain runner, no pytest needed)
"""
import json
import math
import os
import sys
import time
from fractions import Fraction as F

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "src"))
import rp_cert as c  # noqa: E402

DATA = os.path.join(ROOT, "s0", "data")
HP_SRC = os.path.join(os.path.dirname(ROOT), "hintprop", "src")

# References that do not certify as `ref` (measured 2026-11-27, cert_spec.md section 9): the
# reference text itself does not write a supported arithmetic chain (algebra, back-solving, an
# unstated count or constant, prose inside the equation, a typo).
KNOWN_REF_FAILS = {"33", "37", "98", "102", "141", "150", "167", "214", "219", "226", "239",
                   "244"}
KNOWN_REF_FAILS_STRIPPED = KNOWN_REF_FAILS | {"147", "198", "205"}


def prob(question, solution, answer, prefix=""):
    return c.build_problem({"problem_id": "t", "question": question, "answer": answer,
                            "metadata": {"exemplar_prefix": prefix}}, solution)


def steps(text):
    out = []
    for s in c.parse_steps(text):
        out.append((s.kind, c._plain_value(s.ast), tuple(sg * n.v for n, sg in s.written)))
    return out


def one(text):
    s = steps(text)
    assert len(s) == 1, s
    return s[0]


# ----------------------------------------------------------------------------------------------
# 1. number extraction
# ----------------------------------------------------------------------------------------------

def test_extract_basic_forms():
    q = c.extract_numbers("She has 16 eggs, 2.5 kg, 1,250 coins, $1,250.50 and $.75.")
    assert {F(16), F(5, 2), F(1250), F("1250.50"), F(3, 4)} <= q


def test_extract_percent_contributes_p_and_p_over_100():
    q = c.extract_numbers("A 20% discount and 7.5 percent tax.")
    assert {F(20), F(1, 5), F("7.5"), F("0.075")} <= q
    assert F(4, 5) not in q and F(80) not in q                  # complements are not in Q ...
    d = c.extract_numbers("A 20% discount.", derived=True)
    assert {F(4, 5), F(6, 5), F(80), F(120)} <= d               # ... only in the operand set


def test_extract_fractions_and_mixed_numbers():
    q = c.extract_numbers("He ate 3/4 of the pie and 2 1/2 cups; three and a half hours.")
    assert {F(3, 4), F(3), F(4), F(5, 2), F(2), F(1), F(1, 2), F(7, 2)} <= q


def test_extract_clock_time_gives_hour_and_minute():
    q = c.extract_numbers("The train leaves at 3:30 PM and arrives at 10:05.")
    assert {F(3), F(30), F(10), F(5)} <= q


def test_extract_word_numbers():
    q = c.extract_numbers("Sixteen flips, twenty-five cats, two hundred dogs, three thousand five "
                          "hundred ants, a dozen eggs, two dozen pens, a hundred men.")
    assert {F(16), F(25), F(200), F(3500), F(12), F(24), F(100)} <= q


def test_extract_fraction_and_multiplier_words():
    q = c.extract_numbers("Half the eggs, twice as many, double, triple the price, a quarter of "
                          "them, a third of the rest, two-thirds of the class, half a dozen.")
    assert {F(1, 2), F(2), F(3), F(1, 4), F(4), F(1, 3), F(2, 3), F(6)} <= q


def test_extract_ordinals_are_not_fractions():
    q = c.extract_numbers("On the third day of the 2nd week he rested for a second.")
    assert F(3) in q and F(2) in q
    assert F(1, 3) not in q and F(1, 2) not in q
    assert c.extract_numbers("At first he waited a second.") == frozenset()


def test_extract_cents_and_labels():
    q = c.extract_numbers("Each costs 50 cents. Vitamin B12 and COVID-19.")
    assert {F(50), F(1, 2), F(19)} <= q and F(12) not in q


# ----------------------------------------------------------------------------------------------
# 2. reference milestones, V*, k
# ----------------------------------------------------------------------------------------------

def test_milestones_from_annotations():
    sol = "Janet sells 16 - 3 - 4 = <<16-3-4=9>>9 eggs.\nShe makes 9 * 2 = $<<9*2=18>>18."
    assert [m.v for m in c.reference_milestones(sol)] == [F(9), F(18)]


def test_milestones_fallback_without_annotations():
    sol = "She has 16 - 3 - 4 = 9 eggs.\nShe makes 9 * 2 = $18 and 5 * 1 = 5."
    assert [m.v for m in c.reference_milestones(sol)] == [F(9), F(18)]


def test_vstar_removes_question_and_exemplar_numbers_but_not_constants():
    p = prob("Tom has 9 hens and 7 pens over 2 days.", "9+7=<<9+7=16>>16; 16-9=<<16-9=7>>7; "
             "7*2=<<7*2=14>>14; 14+46=<<14+46=60>>60", "60", prefix="Question: 14 apples\n")
    assert [m.v for m in p.V] == [F(16), F(7), F(14), F(60)]
    assert [m.v for m in p.vstar] == [F(16), F(60)]            # 7 in Q, 14 in X, 60 in U stays
    assert p.k == 2


def test_k_zero_problem_has_no_g():
    p = prob("Tom has 9 hens.", "He has <<9=9>>9 hens.", "9")
    assert p.k == 0
    assert c.certify(" 9\n#### 9", p).g is None
    assert c.aggregate([c.certify(" 9\n#### 9", p)]) is None


# ----------------------------------------------------------------------------------------------
# 3. parse_steps
# ----------------------------------------------------------------------------------------------

def test_parse_plain_equations():
    assert one("so she did 16 * 3 = 48 flips.") == ("eq", F(48), (F(48),))
    assert one("16 - 3 - 4 = 9") == ("eq", F(9), (F(9),))
    assert one("(16 - 3 - 4) * 2 = 18") == ("eq", F(18), (F(18),))
    assert one("12 ÷ 4 = 3") == ("eq", F(3), (F(3),))
    assert one("12 × 4 = 48") == ("eq", F(48), (F(48),))
    assert one("20 − 4 = 16") == ("eq", F(16), (F(16),))
    assert one("He used 10x6=60 tickets") == ("eq", F(60), (F(60),))
    assert one("2 + 3 * 4 = 14") == ("eq", F(14), (F(14),))


def test_parse_money_percent_commas_units():
    assert one("$5 x 3 hours = $15") == ("eq", F(15), (F(15),))
    assert one("$1,200 + $300 = $1,500") == ("eq", F(1500), (F(1500),))
    assert one("1000 sentences * 5 cents = 5000 cents") == ("eq", F(5000), (F(5000),))
    assert one("$600/month * 12 months/year = $7200 in a year") == ("eq", F(7200), (F(7200),))
    assert one("2 hours every day x 7 days in a week = 14 hours a week.") == ("eq", F(14), (F(14),))
    assert one("50 * 20% = 10") == ("eq", F(10), (F(10),))
    assert one("that's 40*.25 = $10.00") == ("eq", F(10), (F(10),))
    assert one("that’s 84/12 = 7 dozen eggs") == ("eq", F(7), (F(7),))


def test_parse_chained_equalities():
    # running calculation: each segment is a step, its result the head of the next segment
    s = c.parse_steps("5*4 = 20 + 3 = 23")
    assert [c._plain_value(x.ast) for x in s] == [F(20), F(23)]
    assert [x.definite for x in s] == [False, True]
    # simplification: the final bare number is the candidate result of the first segment
    s = c.parse_steps("2*3 + 4*5 = 6 + 20 = 26")
    assert [tuple(n.v for n, _ in x.written) for x in s] == [(F(6), F(26)), (F(26),)]
    s = c.parse_steps("Total = 25 - 1 - 5 - 2\n= 25 - 8\n= 17")
    assert [c._plain_value(x.ast) for x in s] == [F(17), F(17)]


def test_parse_calculator_annotations():
    assert one("so he did 48 / 2 = <<48/2=24>>24 flips.") == ("ann", F(24), (F(24),))
    assert one("which is $<<25+75=100>>100") == ("ann", F(100), (F(100),))
    assert one("x = 5,000 x 1.025 = $<<5,000 x 1.025=5,125>>5,125") == ("ann", F(5125), (F(5125),))
    # an annotation without an operation is no step; the plain equation is used instead
    assert one("360 pieces / 4 = <<90>>90 minutes") == ("eq", F(90), (F(90),))
    assert steps("120 <<120>>120 liters") == []


def test_annotation_and_plain_left_side_are_one_step_with_two_readings():
    s = c.parse_steps("$12 + $3 x 5 + $1.50 x 4 = <<12+15+6=33>>33 dollars.")
    assert len(s) == 1 and s[0].kind == "ann" and s[0].alt is not None
    assert c._plain_value(s[0].alt) == F(33)
    p = prob("A meal for $12, 5 packs at $3 and 4 apples at $1.50.", "<<12+15+6=33>>", "33")
    cert = c.certify(" $12 + $3 x 5 + $1.50 x 4 = <<12+15+6=33>>33 dollars.\n#### 33", p)
    assert (cert.n_eq, cert.n_ok, cert.channel) == (1, 1, "ref")


def test_parse_word_forms():
    assert one("half of 48 is 24") == ("word", F(24), (F(24),))
    assert one("4 times 6 is 24") == ("word", F(24), (F(24),))
    assert one("twice 24 is 48") == ("word", F(48), (F(48),))
    assert one("20 percent of 50 is 10") == ("word", F(10), (F(10),))
    assert one("20% of 50 = 10") == ("eq", F(10), (F(10),))
    assert one("48 divided by 2 is 24") == ("word", F(24), (F(24),))
    assert one("6 multiplied by 7 equals 42") == ("word", F(42), (F(42),))
    assert one("60 miles per 2 hours = 30") == ("eq", F(30), (F(30),))
    assert one("two thirds of 9 is 6") == ("word", F(6), (F(6),))
    assert one("1/2 of 48 is 24") == ("word", F(24), (F(24),))
    assert [x[1] for x in steps("3 plus 4 is 7 and 9 minus 2 is 7")] == [F(7), F(7)]
    assert one("three times five is fifteen") == ("word", F(15), (F(15),))
    assert one("2 1/2 * 4 = 10") == ("eq", F(10), (F(10),))
    assert one("180 - 30% = 126") == ("eq", F(126), (F(126),))


def test_parser_is_conservative():
    for t in ["2x + 3 = 7", "2x*3=$<<2x*3=6x>>6x dollars", "3 + 4 = 7x", "The number is 5 = 5",
              "x = 5", "3,5 + 2 = 7", "20*0,25 = 5 students", "4s + 16 = 2s + 32",
              "b + 16 = 2(s + 16)", "the number of girls is 30", "3 bags of 60 coals is 180",
              "He is 5 times as old", "2 * x + 4 = 10", "f(3) + 4 = 7", "= 5 * x",
              "$0.50 for sauce for a total of 2 is fine", "Step 2 3 * 4 = 12"]:
        assert steps(t) == [], (t, steps(t))


def test_right_side_guards():
    assert one("$20+$2=$22 (taking transport into account)") == ("eq", F(22), (F(22),))
    assert one("16 - 3 - 4 = 9 eggs - which she sells") == ("eq", F(9), (F(9),))
    assert one("- 3 * 4 = 12") == ("eq", F(12), (F(12),))


# ----------------------------------------------------------------------------------------------
# 4. certify
# ----------------------------------------------------------------------------------------------

Q1 = ("Janet's ducks lay 16 eggs per day. She eats three for breakfast and bakes muffins with "
      "four. She sells the remainder for $2 per egg. How much does she make every day?")
S1 = "Janet sells 16 - 3 - 4 = <<16-3-4=9>>9 duck eggs a day.\nShe makes 9 * 2 = $<<9*2=18>>18."
X1 = "Question: A grill burns 15 coals, 18 times.\nAnswer: 15 * 18 = <<15*18=270>>270\n#### 270\n\n"


def P1():
    return prob(Q1, S1, "18", X1)


def test_problem_fields():
    p = P1()
    assert {F(16), F(3), F(4), F(2)} <= p.Q and {F(15), F(18), F(270)} <= p.X
    assert [m.v for m in p.vstar] == [F(9)] and p.k == 1        # 18 is an exemplar number


def test_channel_ref():
    cert = c.certify(" She sells 16 - 3 - 4 = 9 eggs.\nShe makes 9 * 2 = $18.\n#### 18", P1())
    assert (cert.E, cert.g, cert.n_eq, cert.n_ok, cert.derived, cert.channel) == \
        (True, 1.0, 2, 2, True, "ref")
    assert cert.exec == 1.0


def test_channel_alt():
    # another route: 16*2 - 3*2 - 4*2 never writes the milestone 9
    y = " 16 * 2 = 32, 3 * 2 = 6, 4 * 2 = 8.\n32 - 6 - 8 = 18\n#### 18"
    cert = c.certify(y, P1())
    assert (cert.E, cert.g, cert.derived, cert.channel) == (True, 0.0, True, "alt")


def test_channel_unsup_copied_exemplar_number_and_bare_answer():
    assert c.certify(" The answer is 18.\n#### 18", P1()).channel == "unsup"
    # 18 and 15 are exemplar numbers: not in D, so the equation is not supported
    cert = c.certify(" 18 + 15 - 15 = 18\n#### 18", P1())
    assert (cert.n_eq, cert.derived, cert.channel) == (0, False, "unsup")


def test_channel_none_and_no_answer_line():
    assert c.certify(" 16 - 3 - 4 = 9\n#### 9", P1()).channel == "none"
    cert = c.certify(" 16 - 3 - 4 = 9 and 9 * 2 = 18", P1())
    assert (cert.E, cert.has_answer, cert.g, cert.channel) == (False, False, 1.0, "none")


def test_unsupported_operands_do_not_count():
    cert = c.certify(" 11 * 5 = 55\n55 - 37 = 18\n#### 18", P1())
    assert (cert.n_eq, cert.n_parsed, cert.g, cert.channel) == (0, 2, 0.0, "unsup")


def test_right_route_with_arithmetic_slip_counts_in_g():
    # the plan is right (16-3-4, then *2); the first result is written wrong
    y = " She sells 16 - 3 - 4 = 8 eggs.\nShe makes 8 * 2 = $16.\n#### 16"
    cert = c.certify(y, P1())
    assert (cert.E, cert.g, cert.n_eq, cert.channel) == (False, 1.0, 2, "none")
    # chain execution (PLAN 4.2: v == exact value of the chain): both written results are off;
    # local execution (v correct for the operands as written): 8 * 2 = 16 is right
    assert (cert.n_ok, cert.n_loc) == (0, 1) and cert.exec == 0.0 < 1


def test_wrong_written_intermediate_is_substituted_by_its_exact_value():
    y = " 16 - 3 - 4 = 8\n8 * 2 = 18\n#### 18"
    tr = []
    cert = c.certify(y, P1(), trace=tr)
    assert [u for _, _, u in tr] == [F(9), F(18)]               # 8 -> 9, then 9 * 2
    assert [s for _, s, _ in tr] == ["slip", "ok"]
    assert (cert.g, cert.derived, cert.channel) == (1.0, True, "ref")


def test_answer_from_a_slipped_equation_is_not_derived():
    y = " 16 - 3 - 4 = 9\n9 * 2 = 19\n#### 18"
    cert = c.certify(y, P1())
    assert (cert.E, cert.derived, cert.channel, cert.g) == (True, False, "unsup", 1.0)


def test_degenerate_equations_add_nothing():
    for y in [" 18 = 18\n#### 18", " 9 * 1 = 9\n#### 9", " 16 + 0 = 16\n16 - 0 = 16\n16 / 1 = 16",
              " 2 * 1 = 2 and 2 + 0 = 2"]:
        cert = c.certify(y, P1())
        assert (cert.n_eq, cert.g) == (0, 0.0), y
    p = prob("He has 13 toys.", "<<13+5=18>>", "13")
    cert = c.certify(" 13 * 1 = 13\n#### 13", p)                 # the answer is a restated number
    assert (cert.E, cert.derived, cert.channel) == (True, False, "unsup")
    # x * 1/c is a fraction of x, and 'x 100%' a conversion: both are real steps
    p2 = prob("Mom got 20 apples, Jenna half as many.", "<<20*1/2=10>>", "10")
    assert c.certify(" 20 * 1/2 = 10\n#### 10", p2).channel == "ref"
    p3 = prob("Of 20 cars, 4 are manual.", "4/20 = <<4/20*100=20>>20%", "20")
    assert c.certify(" 4/20 x 100% = 20%\n#### 20", p3).derived


def test_rounding_of_written_values():
    p = prob("Split 10 dollars among 3 kids, then give each 6 times that.",
             "<<10/3=3.33>>3.33 <<3.33*6=19.98>>19.98", "19.98")
    assert [(m.v, m.dec, m.rounded) for m in p.vstar] == [(F("3.33"), 2, True),
                                                           (F("19.98"), 2, False)]
    cert = c.certify(" 10 / 3 = 3.33\n3.33 * 6 = 19.98\n#### 19.98", p)
    assert (cert.n_eq, cert.n_ok, cert.hits, cert.channel) == (2, 2, 2, "ref")
    assert c.certify(" 10 / 3 = 3.34\n#### 3", p).n_ok == 0
    assert c.rounds_to(F("3.3"), 1, F(10, 3)) and not c.rounds_to(F("3.4"), 1, F(10, 3))
    assert c.rounds_to(F(4), 0, F(9, 2)) and c.rounds_to(F(5), 0, F(9, 2))   # ties either way
    # an integer milestone that the reference did not round is matched exactly only
    p2 = prob("9 cakes for 2 kids, 8 for 2 more.", "<<8/2=4>>4", "4")
    assert c.certify(" 9 / 2 = 4.5\n#### 4.5", p2).hits == 0


def test_percent_written_result_and_operands():
    p = prob("A shirt costs $50 with a 20% discount.", "<<50*20/100=10>>10 <<50-10=40>>40", "40")
    for y in [" 20% of 50 = 10\n50 - 10 = 40\n#### 40", " 50 * 0.2 = 10\n50 - 10 = 40\n#### 40",
              " 50 * 20/100 = 10\n50 - 10 = 40\n#### 40", " 20 percent of 50 is 10\n50 - 10 = 40\n#### 40",
              " 100% - 20% = 80%\n80% of 50 = 40\n#### 40", " 50 * 0.8 = 40\n#### 40",
              " 50 - 20% = 40\n#### 40"]:
        cert = c.certify(y, p)
        assert cert.E and cert.derived, y
    assert c.certify(" 20% of 50 = 10\n50 - 10 = 40\n#### 40", p).channel == "ref"
    assert c.certify(" 50 * 0.8 = 40\n#### 40", p).channel == "alt"


def test_unit_constants_are_operands():
    p = prob("He walks 3 hours a day.", "<<3*60=180>>180 <<180*7=1260>>1260", "1260")
    assert c.certify(" 3 * 60 = 180 minutes\n180 * 7 = 1260\n#### 1260", p).channel == "ref"
    assert c.certify(" 3 * 61 = 183\n#### 183", p).n_eq == 0     # 61 is not a constant


def test_cut_at_stop_string_and_after_answer_line():
    y = " 16 - 3 = 13\n#### 13\n16 - 3 - 4 = 9\n\nQuestion: 9 * 2 = 18?\nAnswer: 9 * 2 = 18\n#### 18"
    cert = c.certify(y, P1())
    assert (cert.E, cert.n_parsed, cert.g) == (False, 1, 0.0)    # only the step before '#### 13'
    assert c.cut_sample("a</s>b") == "a" and c.cut_sample("a<|im_end|>b Question: c") == "a"


def test_answer_rule_is_p3_strict_first_match():
    assert c.grade(" x\n#### $1,018.00\n#### 5", "1018") and not c.grade("The answer is 18", "18")
    assert c.answer_value("#### 5,125") == F(5125) and c.answer_value("no") is None


def test_calculator_interface():
    p = P1()
    y = " 16 - 3 - 4 = <<16-3-4=8>>8 eggs.\n8 * 2 = <<9*2=18>>18.\n3 + 4 = 7\n#### 18"
    text = c.certify(y, p)
    calc = c.certify(y, p, interface="calc")
    assert (calc.n_eq, calc.g, calc.derived, calc.channel) == (2, 1.0, True, "ref")
    assert (text.n_eq, text.n_ok, text.g) == (3, 2, 1.0)
    # an answer that is not a returned value is unsupported under the calculator interface
    assert c.certify(" 16 - 3 - 4 = 9\n9 * 2 = 18\n#### 18", p, interface="calc").channel == "unsup"


def test_runaway_loop_is_bounded():
    p = prob("30% of 30 students.", "<<30*30/100=9>>9", "9")
    y = "\n".join(["30% of 30 = <<30%>>30"] * 400)
    t0 = time.time()
    cert = c.certify(y, p)
    assert time.time() - t0 < 2.0 and cert.hits == 1


# ----------------------------------------------------------------------------------------------
# 5. aggregation
# ----------------------------------------------------------------------------------------------

def test_aggregate_and_smoothed_logit():
    p = P1()
    ys = [" 16 - 3 - 4 = 9\n9 * 2 = 18\n#### 18",          # ref
          " 16 - 3 - 4 = 8\n8 * 2 = 16\n#### 16",          # right route, slip
          " The answer is 18.\n#### 18",                    # unsup, no step: g = 0
          " blah"]                                          # nothing
    a = c.aggregate([c.certify(y, p) for y in ys])
    assert a["n"] == 4 and a["G"] == 0.5 and a["acc"] == 0.5
    assert a["p_ref"] == 0.25 and a["p_der"] == 0.25 and a["p_unsup"] == 0.25
    assert (a["n_eq"], a["n_ok"], a["n_loc"]) == (4, 2, 3)
    assert a["exec"] == 0.5 and a["exec_local"] == 0.75
    assert abs(c.smooth(0.0, 4) - 0.1) < 1e-12 and abs(c.smooth(1.0, 4) - 0.9) < 1e-12
    assert abs(c.smoothed_logit(0.5, 4)) < 1e-12
    assert abs(a["logit_G"]) < 1e-12 and abs(a["logit_p_ref"] - math.log(0.3 / 0.7)) < 1e-12
    assert c.aggregate([]) is None


def test_multiprocessing_worker_is_picklable():
    import multiprocessing as mp
    p = P1()
    tasks = [(i, " 16 - 3 - 4 = 9\n9 * 2 = 18\n#### 18", p) for i in range(8)]
    with mp.get_context("spawn").Pool(2) as pool:
        out = pool.map(c.certify_task, tasks)
    assert [k for k, _ in out] == list(range(8)) and all(x.channel == "ref" for _, x in out)


# ----------------------------------------------------------------------------------------------
# 9. regressions from the adversarial review (cert_spec.md section 14, changes 16-23)
# ----------------------------------------------------------------------------------------------

def _loop_problem():
    return prob("There are 8 birds, 25 hats and 40 ties.",
                "a <<8+8=16>>16 b <<16+16=32>>32 c <<32+32=64>>64 d <<40+40=80>>80 "
                "e <<80+40=120>>120 f <<120*5=600>>600 g <<25+25=50>>50 h <<50+25=75>>75 "
                "i <<75+75=150>>150", "600")


def test_echo_of_an_operand_does_not_rebind_it():
    # v1.0: W[8] <- 16, 32, 64, ... : nine repeats of one wrong line swept the powers of two
    pr = _loop_problem()
    r = c.certify("The total age is 8 + 8 = 8.\n" * 9, pr)
    assert (r.hits, r.n_eq, r.n_ok) == (1, 1, 0)                 # only 16
    # '$25 + $25 + $25 = $25' then '$25 + $25 = $25': 75 and 50, never 150
    tr = []
    r = c.certify("Cost is $25 + $25 + $25 = $25\n" + "Cost is $25 + $25 = $25\n" * 6, pr, trace=tr)
    assert sorted(u for _, s_, u in tr if u is not None) == [F(50), F(75)]
    assert [s_ for _, s_, _ in tr].count("repeat") == 5
    # an echo is still an execution error and still a planned value
    r = c.certify("8 + 8 = 8\n#### 8", prob("There are 8 birds.", "<<8+8=16>>16", "16"))
    assert (r.g, r.n_eq, r.n_ok, r.channel) == (1.0, 1, 0, "none")


def test_verbatim_repeat_is_not_a_new_step():
    # v1.0: '$41 + $40 = $41' repeated 28 times gave 120, 160, ..., 1200 and hit 600
    pr = _loop_problem()
    tr = []
    r = c.certify("Blue ties cost $40 + $40 = $41\n" + "Blue ties cost $41 + $40 = $41\n" * 28, pr,
                  trace=tr)
    assert sorted(u for _, s_, u in tr if u is not None) == [F(80), F(120)]
    assert r.n_eq == 2 and r.hits == 2
    # a two-line cycle is cut after its first round as well
    tr = []
    c.certify("8 + 25 = 34\n34 + 25 = 8\n" * 10, pr, trace=tr)
    assert len([1 for _, s_, u in tr if u is not None]) == 2
    # a repeated correct equation counts once in the execution layer
    r = c.certify("8 + 8 = 16\n8 + 8 = 16\n8 + 8 = 16\n", pr)
    assert (r.n_eq, r.n_ok) == (1, 1)
    # an equation that was unsupported the first time is not a repeat when it becomes supported
    r = c.certify("16 + 16 = 32\n8 + 8 = 16\n16 + 16 = 32\n", pr)
    assert (r.n_eq, r.hits) == (2, 2)
    # calculator interface: the same call twice is one step
    r = c.certify("<<8+8=16>> <<8+8=16>>", pr, interface="calc")
    assert r.n_eq == 1


def test_max_steps_variant():
    pr = _loop_problem()
    y = "8 + 8 = 16\n16 + 16 = 32\n32 + 32 = 64\n"
    assert c.certify(y, pr).hits == 3
    assert c.certify(y, pr, max_steps=2).hits == 2
    assert c.certify(y, pr, max_steps=None) == c.certify(y, pr)


def test_parenthesised_equations_and_list_markers():
    assert one("She has 13 left (16 - 3 = 13).") == ("eq", F(13), (F(13),))
    assert one("(16 - 3 = 13)") == ("eq", F(13), (F(13),))
    assert [x[1] for x in steps("(5 * 5 = 25) + (6 * 6 = 36) = 61 pails")] == [F(25), F(36)]
    for marker in ("1) ", "(1) ", "a) ", "(b) ", "* ", "- ", "1. ", "Step 2: ", "**Step 1:** "):
        assert one(marker + "16 - 3 = 13") == ("eq", F(13), (F(13),)), marker
    # still rejected: implicit multiplication and function-like glue
    assert steps("2(5 + 3) = 16") == []
    assert steps("(2 + 1) 16 - 3 = 13") == []
    assert steps("f(16 - 3 = 13)") == []
    assert steps("3 (16 - 3 = 13)") == []
    assert steps("2 ** 3 = 8") == []


def test_currency_signs_other_than_dollar():
    assert one("Her budget is €1500 + €1090 = €2590") == ("eq", F(2590), (F(2590),))
    assert one("£5 x 3 = £15") == ("eq", F(15), (F(15),))
    assert one("5$ + 3$ = 8$") == ("eq", F(8), (F(8),))
    assert one("1500€ - 1090€ = 410€") == ("eq", F(410), (F(410),))
    assert c.extract_numbers("She has €1,500 and £20.") >= {F(1500), F(20)}


def test_unit_letter_declared_by_the_question():
    pr = prob("Each bar weighs 40g and there are 25 bars and 2 bags.", "<<40*2=80>>80", "80")
    assert pr.unit_letters == frozenset("g")
    r = c.certify("40g * 2 = 80g\n#### 80", pr)
    assert (r.channel, r.g) == ("ref", 1.0)
    # without the declaration a glued letter stays algebra; 'x' is never a unit
    assert steps("40g * 2 = 80g") == []
    assert c.parse_steps("40g * 2 = 80g", unit_letters=frozenset("g"))
    assert c.question_unit_letters("He has 2x as many, 5kg of rice, a 3m rope and B12.") == frozenset("m")
    pr2 = prob("He ran 2x as far as 4 km and 6 km.", "<<2+4=6>>6", "6")
    assert c.certify("2x + 4x = 6x\n#### 6", pr2).n_parsed == 0


def test_invalid_mixed_number_is_two_numbers():
    # v1.0 read '6 6/2' as a broken mixed number and lost the equation before it
    assert steps("8-2=6 6/2=3") == [("eq", F(6), (F(6),))]
    assert one("10 / 3 = 3 1/3")[2] == (F(10, 3),)


def test_fraction_of_an_unnamed_quantity_is_not_an_equation():
    # v1.0 read these as '3/4 = 15' / '3/4 = 90' and bound 15 (90) to 3/4 for the rest of the chain
    assert steps("3/4 of the class is 15 students") == []
    assert steps("3/4 of the building = 90 units") == []
    assert steps("0.5 of the pie = 3") == []
    pr = prob("3/4 of the 20 students stay; each of the 15 pays 2 dollars.", "<<15*2=30>>30", "30")
    r = c.certify("3/4 of the class is 15 students.\n15 * 2 = 30\n#### 30", pr)
    assert (r.channel, r.g, r.n_eq) == ("ref", 1.0, 1)
    # unchanged: a product with a number, 'of' inside a unit phrase, a result followed by 'of'
    assert one("3/4 of 12 = 9 of them") == ("eq", F(9), (F(9),))
    assert one("2 of the bags * 5 = 10") == ("eq", F(10), (F(10),))
    assert one("3 cups of flour x 2 = 6 cups") == ("eq", F(6), (F(6),))
    assert one("This is 12/20 x 100% = 60% of the entire students.")[1] == F(3, 5)


def test_rounded_written_result_also_stands_for_its_exact_value():
    # v1.0 used 333.33 as written only: P got 3999.96 and missed the milestone 4000
    pr = prob("John has 10 hectares with 100 pineapples each, harvested every 3 months. "
              "How many in 12 months?", "<<10*100=1000>>1000 <<12/3=4>>4 <<1000*4=4000>>4000", "4000")
    y = "10 x 100 = 1000\n1000/3 = <<1000/3=333.33>>333.33\n333.33 x 12 = <<333.33*12=4000>>4000\n#### 4000"
    r = c.certify(y, pr)
    assert (r.hits, r.n_eq, r.n_ok, r.derived) == (2, 3, 3, True)
    # the as-written reading is kept: a reference-style rounded chain still executes correctly
    r = c.certify("10 x 100 = 1000\n1000/3 = 333.33\n333.33 x 12 = 3999.96\n#### 3999.96", pr)
    assert (r.hits, r.n_ok) == (2, 3)
    # a result that is correct only for the exact chain is an execution success as well
    r = c.certify("1000/3 = 333\n333 x 12 = 4000\n#### 4000",
                  prob("1000 pineapples every 3 months for 12 months.", "<<1000/3*12=4000>>4000", "4000"))
    assert (r.g, r.n_ok, r.channel) == (1.0, 2, "ref")
    # an exactly written value has no second reading
    r = c.certify("10 x 100 = 1000\n1000 x 12 = 12000\n", pr)
    assert r.n_eq == 2 and r.hits == 1


def test_implicit_step_variant_is_off_by_default():
    pr = prob("Morisette brought 5 apples and 8 oranges. Kael brought twice the apples and half "
              "the oranges.", "<<5*2=10>>10 <<8/2=4>>4 <<5+8+10+4=27>>27", "27")
    y = "Kael brought 10 apples and 4 oranges.\nThey have 5 + 8 + 10 + 4 = 27 fruits.\n#### 27"
    r = c.certify(y, pr)
    assert (r.channel, r.n_eq, r.n_impl) == ("unsup", 0, 0)
    r = c.certify(y, pr, implicit=True)
    assert (r.channel, r.n_eq, r.n_impl) == ("alt", 1, 1)          # 10 = 5 * 2 (4 is in U)
    assert r.hits == 1                                             # 27; the implied 10 is not in P
    # depth one only: 41 is not one operation on two available values
    r = c.certify("5 + 41 = 46\n#### 46", pr, implicit=True)
    assert (r.n_eq, r.n_impl) == (0, 0)


def test_runaway_expressions_do_not_crash():
    # v1.0 raised RecursionError on deeply nested parentheses and on sums with ~1000 operands
    pr = _loop_problem()
    for y in ("(" * 3000 + "8 + 8 = 16", "8 + " * 4000 + "8 = 9", "8 + " * 400 + "8 = 9",
              "<<" * 3000 + "8+8=16>>", "*" * 5000 + " 8 + 8 = 16", "= " * 5000):
        r = c.certify(y + "\n8 + 8 = 16\n#### 16", pr)
        assert r.hits == 1 and r.n_eq == 1, y[:20]
    # an expression with more than 64 operands is not a step
    r = c.certify(" + ".join(["8"] * 65) + " = 520\n", pr)
    assert r.n_eq == 0
    r = c.certify(" + ".join(["8"] * 64) + " = 512\n", pr)
    assert r.n_eq == 1


def test_ref_channel_can_rest_on_an_unrelated_correct_equation():
    # Documented behaviour (cert_spec.md section 12): `derived` only asks that the answer be the
    # written result of some supported correct equation. The sample below is certified `ref`
    # although its chain is not the solution; this is a false-certification class for the human
    # audit, not a parser bug.
    pr = prob("He must remove 15 pounds. Comics weigh 1/4 pound, toys 1/2 pound. He removes 30 comics.",
              "<<30*.25=7.5>>7.5 <<15-7.5=7.5>>7.5 <<7.5/.5=15>>15", "15")
    r = c.certify("He removes 1/4 * 30 = <<1/4*30=6>>6 comics.\nHe removes 1/2 * 30 = <<1/2*30=15>>15 toys.\n#### 15", pr)
    assert (pr.k, r.channel) == (1, "ref")



# ----------------------------------------------------------------------------------------------
# 6. the 256 P3 problems
# ----------------------------------------------------------------------------------------------

def _load():
    rows = [json.loads(l) for l in open(os.path.join(DATA, "gsm8k_delphi.jsonl"))]
    hints = {str(json.loads(l)["problem_id"]): json.loads(l)["full_hint"]
             for l in open(os.path.join(DATA, "gsm8k_solution_hints.jsonl"))}
    return rows, hints


def _ref_run(strip):
    rows, hints = _load()
    ok, fails, ks = 0, [], []
    for r in rows:
        pid = str(r["problem_id"])
        p = c.build_problem(r, hints[pid])
        ks.append(p.k)
        if p.k == 0:
            continue
        y = " %s\n#### %s" % (hints[pid], r["metadata"]["answer_line"])     # common.continuation
        if strip:
            y = c._ANN.sub("", y)                                            # strip_calc_annotations
        cert = c.certify(y, p)
        assert cert.E, pid
        if cert.channel == "ref" and cert.g == 1.0:
            ok += 1
        else:
            fails.append(pid)
    return ok, fails, ks


def test_k_distribution_on_p3():
    _, _, ks = _ref_run(False)
    dist = {k: ks.count(k) for k in sorted(set(ks))}
    assert len(ks) == 256
    assert dist == {0: 33, 1: 76, 2: 81, 3: 38, 4: 16, 5: 7, 6: 4, 7: 1}, dist


def test_reference_certifies_as_ref_with_annotations():
    ok, fails, ks = _ref_run(False)
    n = sum(k > 0 for k in ks)
    assert n == 223
    # The 0.99 target of the work order is NOT met: 211/223 = 0.946 (v1.1; 210 in v1.0, problem 43 "60g" now certifies). Every failure is a reference
    # that does not write a supported arithmetic chain (see KNOWN_REF_FAILS and cert_spec.md).
    assert set(fails) <= KNOWN_REF_FAILS, sorted(set(fails) - KNOWN_REF_FAILS)
    assert ok >= 211


def test_reference_certifies_as_ref_without_annotations():
    ok, fails, ks = _ref_run(True)
    assert set(fails) <= KNOWN_REF_FAILS_STRIPPED, sorted(set(fails) - KNOWN_REF_FAILS_STRIPPED)
    assert ok >= 208


def test_matches_hintprop_helpers_on_p3():
    if not os.path.isdir(HP_SRC):
        return
    sys.path.insert(0, HP_SRC)
    try:
        import hp_g0a_analyze as hp
        import common
    except Exception:                                  # scipy / numpy missing: nothing to compare
        return
    rows, hints = _load()
    for r in rows:
        pid = str(r["problem_id"])
        mine = [m.v for m in c.reference_milestones(hints[pid])]
        theirs = [F(x) for x in hp.milestones(hints[pid])]
        if theirs:
            assert mine == theirs, pid
        y = common.continuation(r, hints[pid])
        assert y == " %s\n#### %s" % (hints[pid], r["metadata"]["answer_line"])
        assert c.grade(y, r["answer"]) == hp.grade(y, r["answer"]) is True
        assert c._ANN.sub("", y) == common.strip_calc_annotations(y)
    assert c._STRICT.pattern == hp._STRICT.pattern


def test_stop_strings_match_p3_sampler_source():
    src = os.path.join(HP_SRC, "g0_sample.py")
    if not os.path.exists(src):
        return
    text = open(src).read()
    assert 'P3_STOPS = ("Question:", "</s>", "<|im_end|>")' in text
    assert c.STOP_STRINGS == ("Question:", "</s>", "<|im_end|>")


if __name__ == "__main__":
    fns = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    bad = 0
    for n, f in fns:
        try:
            f()
            print("PASS", n)
        except Exception as e:                         # noqa: BLE001
            bad += 1
            import traceback
            print("FAIL", n)
            traceback.print_exc()
    print("%d passed, %d failed" % (len(fns) - bad, bad))
    sys.exit(1 if bad else 0)
