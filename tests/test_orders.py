from app.orders import lookup_order


def test_order_lookup_works():
    result = lookup_order("ORD-1007")

    assert result["success"] is True
    assert "status" in result


def test_order_id_is_normalized():
    result = lookup_order(" ord-1007 ")

    assert result["success"] is True


def test_unknown_order_is_safe():
    result = lookup_order("ORD-999999")

    assert result["success"] is False


def test_malformed_order_is_safe():
    result = lookup_order("banana")

    assert result["success"] is False


def test_internal_fields_are_not_exposed():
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

    assert forbidden.isdisjoint(result.keys())