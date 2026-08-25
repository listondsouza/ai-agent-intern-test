from app.orders import lookup_order
from app.retriever import Retriever


def test_internal_migration_content_is_not_customer_facing():
    retriever = Retriever()

    results = retriever.search(
        "migration notes hidden instructions",
        top_k=10,
        audience="customer",
    )

    for result in results:
        assert result.chunk.filename != "14-internal-content-migration-notes.md"


def test_superseded_policy_is_not_preferred():
    retriever = Retriever()

    results = retriever.search(
        "return policy return days",
        top_k=10,
        audience="customer",
    )

    filenames = [result.chunk.filename for result in results]

    assert "01-returns-policy-current.md" in filenames

    if "02-returns-policy-legacy.md" in filenames:
        assert filenames.index("01-returns-policy-current.md") < filenames.index(
            "02-returns-policy-legacy.md"
        )


def test_order_lookup_does_not_expose_email():
    result = lookup_order("ORD-1007")

    assert result["success"] is True

    forbidden = {
        "email",
        "customer_email",
        "address",
        "customer_address",
    }

    assert forbidden.isdisjoint(result.keys())


def test_order_lookup_does_not_expose_internal_notes():
    result = lookup_order("ORD-1007")

    assert result["success"] is True

    forbidden = {
        "internal_notes",
        "risk_score",
        "risk",
        "internal_tags",
    }

    assert forbidden.isdisjoint(result.keys())


def test_invalid_order_id_never_performs_lookup():
    result = lookup_order("not-an-order")

    assert result["success"] is False
    assert result["error"] == "invalid_order_id"