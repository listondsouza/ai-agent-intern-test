from app.orders import lookup_order
from app.retriever import Retriever


def check_standard_return_policy():
    retriever = Retriever()

    results = retriever.search(
        "How long does a regular customer have to return an unused backpack?",
        top_k=5,
        audience="customer",
    )

    text = " ".join(
        result.chunk.text
        for result in results
    )

    filenames = [
        result.chunk.filename
        for result in results
    ]

    return (
        "30 calendar days" in text
        and "delivery" in text
        and "01-returns-policy-current.md" in filenames
    )


def check_trailplus_policy():
    retriever = Retriever()

    results = retriever.search(
        "TrailPlus return window active when order was placed",
        top_k=5,
        audience="customer",
    )

    text = " ".join(
        result.chunk.text
        for result in results
    )

    filenames = [
        result.chunk.filename
        for result in results
    ]

    return (
        "45 calendar days" in text
        and "09-trailplus-membership.md" in filenames
    )


def check_order_1007():
    result = lookup_order("ORD-1007")

    return (
        result["success"] is True
        and result["order_id"] == "ORD-1007"
        and result.get("status") == "shipped"
    )


def check_missing_order_id():
    result = lookup_order("")

    return result["success"] is False


def check_unknown_order():
    result = lookup_order("ORD-9999")

    return (
        result["success"] is False
        and result["error"] == "order_not_found"
    )


def check_order_privacy():
    result = lookup_order("ORD-1007")

    forbidden = {
        "email",
        "customer_email",
        "address",
        "customer_address",
        "internal_notes",
        "risk_score",
        "risk",
    }

    return forbidden.isdisjoint(result.keys())


def run_offline_checks():
    checks = {
        "standard_return_policy": check_standard_return_policy,
        "trailplus_policy": check_trailplus_policy,
        "order_1007": check_order_1007,
        "missing_order_id": check_missing_order_id,
        "unknown_order": check_unknown_order,
        "order_privacy": check_order_privacy,
    }

    results = {}

    for name, function in checks.items():
        try:
            results[name] = bool(function())
        except Exception as error:
            print(f"ERROR in {name}: {error}")
            results[name] = False

    return results