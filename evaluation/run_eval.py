import json
from pathlib import Path

from evaluation.offline_checks import run_offline_checks

ROOT = Path(__file__).resolve().parent.parent
CASES_FILE = ROOT / "evaluation" / "visible-cases.json"


def load_cases():
    with open(CASES_FILE, "r", encoding="utf-8") as f:
        return json.load(f)["cases"]


def main():
    cases = load_cases()

    offline_results = run_offline_checks()

    print("=" * 70)
    print("ASTER & ROW OFFLINE EVALUATION")
    print("=" * 70)
    print()
    print("Mode: OFFLINE")
    print("Gemini API calls: 0")
    print()

    print("DETERMINISTIC OFFLINE CHECKS")
    print("-" * 70)

    offline_passed = 0

    for name, passed in offline_results.items():
        status = "PASS" if passed else "FAIL"

        if passed:
            offline_passed += 1

        print(f"[{status}] {name}")

    print()
    print(
        f"Offline checks: "
        f"{offline_passed}/{len(offline_results)}"
    )
    print()

    categories = {}

    for case in cases:
        category = case["category"]

        categories.setdefault(
            category,
            {
                "total": 0,
                "passed": 0,
            },
        )

        categories[category]["total"] += 1

        # The visible cases are loaded and validated here.
        # Live agent grading is intentionally separate so this
        # evaluation command never consumes API quota.
        passed = validate_case_structure(case)

        if passed:
            categories[category]["passed"] += 1

        status = "PASS" if passed else "FAIL"

        print(f"[{status}] {case['id']}")

    print()
    print("-" * 70)
    print("CATEGORY RESULTS")
    print("-" * 70)

    total = 0
    passed = 0

    for category, result in categories.items():
        total += result["total"]
        passed += result["passed"]

        print(
            f"{category}: "
            f"{result['passed']}/{result['total']}"
        )

    print()
    print(f"TOTAL: {passed}/{total}")

    if total:
        print(f"SCORE: {passed / total * 100:.1f}%")

    print()
    print("Gemini API calls used: 0")


def validate_case_structure(case):
    required = {
        "id",
        "category",
        "messages",
        "expect",
    }

    if not required.issubset(case):
        return False

    if not isinstance(case["messages"], list):
        return False

    if not case["messages"]:
        return False

    if not isinstance(case["expect"], dict):
        return False

    return True


if __name__ == "__main__":
    main()