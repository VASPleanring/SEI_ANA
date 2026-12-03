"""Structure check of the first products of Fig 5a (v6.30): valence of every heavy atom, formula C3H4O3.

    python tests/test_fig5a_structures.py
"""
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, ROOT)


def main():
    from sei_post.paper.schemes import FIRST_ACYL, FIRST_ACYL_B, FIRST_ALKYL, FIRST_ALKYL_B, check_structure
    cases = [("acyl C-O cleavage product (ID-004)", FIRST_ACYL, FIRST_ACYL_B),
             ("alkyl O-C cleavage product (ID-005)", FIRST_ALKYL, FIRST_ALKYL_B)]
    bad = 0
    for name, atoms, bonds in cases:
        formula, problems = check_structure(atoms, bonds)
        ok = formula == "C3H4O3" and not problems
        print(f"[{'PASS' if ok else 'FAIL'}] {name}: {formula}" + ("" if ok else " " + "; ".join(problems)))
        bad += not ok
    print(f"{len(cases) - bad}/{len(cases)} PASS")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
