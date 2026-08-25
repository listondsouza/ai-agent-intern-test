import json
import re
from pathlib import Path


ORDERS_FILE = Path(__file__).resolve().parent.parent / "data" / "orders.json"


def _load_orders():
    with open(ORDERS_FILE, "r", encoding="utf-8") as f:
        data = json.load(f)

    return data["orders"]


def _normalize_order_id(order_id: str) -> str:
    return order_id.strip().upper()


def lookup_order(order_id: str):
    """
    Safe customer-facing order lookup.

    Returns only customer-safe fields.
    """

    if not isinstance(order_id, str):
        return {
            "success": False,
            "error": "invalid_order_id",
        }

    normalized_id = _normalize_order_id(order_id)

    if not re.fullmatch(r"ORD-\d{4}", normalized_id):
        return {
            "success": False,
            "error": "invalid_order_id",
            "message": "Please provide a valid order ID such as ORD-1007.",
        }

    orders = _load_orders()

    order = next(
        (
            item
            for item in orders
            if isinstance(item, dict)
            and str(item.get("order_id", "")).upper()
            == normalized_id
        ),
        None,
    )

    if order is None:
        return {
            "success": False,
            "error": "order_not_found",
            "order_id": normalized_id,
        }

    result = {
        "success": True,
        "order_id": normalized_id,
        "status": order.get("status"),
    }

    # Only expose delivery information when appropriate.
    status = str(order.get("status", "")).lower()

    if status not in {"cancelled", "returned"}:
        if order.get("tracking_number"):
            result["tracking_number"] = order["tracking_number"]

        if order.get("carrier"):
            result["carrier"] = order["carrier"]

        if order.get("estimated_delivery"):
            result["estimated_delivery"] = order[
                "estimated_delivery"
            ]

    return result