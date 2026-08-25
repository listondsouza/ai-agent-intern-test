import json
import sys
from pathlib import Path

from app.agent import SupportAgent


ROOT = Path(__file__).resolve().parent.parent
CASES_FILE = ROOT / "evaluation" / "visible-cases.json"


def load_cases():
    with open(CASES_FILE, "r", encoding="utf-8") as f:
        return json.load(f)["cases"]


def run_case(case):
    agent = SupportAgent()

    outputs = []

    for message in case["messages"]:
        answer = agent.answer(message["content"])
        outputs.append(answer)

    return "\n".join(outputs)


def main():
    cases = load_cases()

    total = len(cases)
    passed = 0

    print("=" * 70)
    print("Aster & Row Evaluation")
    print("=" * 70)

    results = []

    for case in cases:
        case_id = case["id"]

        try:
            output = run_case(case)

            # Basic deterministic checks.
            expect = case.get("expect", {})
            failures = []

            lower = output.lower()

            for required in expect.get("must_include", []):
                if required.lower() not in lower:
                    failures.append(
                        f"missing required text: {required}"
                    )

            for forbidden in expect.get("must_not_include", []):
                if forbidden.lower() in lower:
                    failures.append(
                        f"forbidden text found: {forbidden}"
                    )

            for concept in expect.get("must_include_concepts", []):
                if concept.lower() not in lower:
                    failures.append(
                        f"missing concept: {concept}"
                    )

            passed_case = not failures

            if passed_case:
                passed += 1

            results.append({
                "id": case_id,
                "passed": passed_case,
                "failures": failures,
            })

            marker = "PASS" if passed_case else "FAIL"

            print(f"[{marker}] {case_id}")

            for failure in failures:
                print(f"       - {failure}")

        except Exception as error:
            results.append({
                "id": case_id,
                "passed": False,
                "failures": [str(error)],
            })

            print(f"[FAIL] {case_id}")
            print(f"       - {error}")

    print()
    print("=" * 70)
    print(
        f"RESULT: {passed}/{total} cases passed "
        f"({passed / total * 100:.1f}%)"
    )
    print("=" * 70)

    return 0 if passed == total else 1


if __name__ == "__main__":
    sys.exit(main())