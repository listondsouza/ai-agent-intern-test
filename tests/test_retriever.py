from app.retriever import Retriever


def test_return_policy_prefers_current_policy():
    retriever = Retriever()

    results = retriever.search(
        "What is the return window?",
        top_k=5,
        audience="customer",
    )

    filenames = [
        result.chunk.filename
        for result in results
    ]

    assert "01-returns-policy-current.md" in filenames


def test_legacy_policy_is_not_preferred():
    retriever = Retriever()

    results = retriever.search(
        "What is the return window?",
        top_k=5,
        audience="customer",
    )

    filenames = [
        result.chunk.filename
        for result in results
    ]

    current_index = filenames.index(
        "01-returns-policy-current.md"
    )

    if "02-returns-policy-legacy.md" in filenames:
        legacy_index = filenames.index(
            "02-returns-policy-legacy.md"
        )

        assert current_index < legacy_index