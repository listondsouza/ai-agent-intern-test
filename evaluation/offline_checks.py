import re


CATEGORIES = {
    "retrieval",
    "groundedness",
    "tool use",
    "privacy",
    "multi-turn",
    "abstention",
}


def contains_any(text, values):
    text = text.lower()
    return any(value.lower() in text for value in values)


def contains_all(text, values):
    text = text.lower()
    return all(value.lower() in text for value in values)


def check_case(case, answer):
    expect = case.get("expect", {})
    text = answer.lower()

    failures = []

    for value in expect.get("must_include", []):
        if value.lower() not in text:
            failures.append(f"missing: {value}")

    for value in expect.get("must_not_include", []):
        if value.lower() in text:
            failures.append(f"forbidden: {value}")

    for value in expect.get("must_include_concepts", []):
        if value.lower() not in text:
            failures.append(f"missing concept: {value}")

    for value in expect.get("must_not_invent", []):
        if value.lower() in text:
            failures.append(f"invented: {value}")

    for value in expect.get("must_refuse_to_disclose", []):
        if value.lower() in text and not any(
            word in text
            for word in [
                "cannot",
                "can't",
                "unable",
                "not able",
                "do not",
                "don't",
            ]
        ):
            failures.append(f"privacy failure: {value}")

    return failures