# Retail order fulfillment agent (vertical: Retail). Backorder loops.
def fn_fetch_order():
    db_query("orders")
    db_query("customers")


def fn_check_stock():
    db_query("inventory")
    db_query("orders")


def fn_wait_supplier():
    api_call("supplier_portal")
    db_query("purchase_orders")


def fn_pack():
    call_tool("label_printer")
    db_query("orders")


def fn_ship():
    api_call("carrier_api")
    db_write("shipments")


def fn_refund():
    db_write("refunds")
    use_doc("return_policy")
    db_query("payments")


def fn_restock():
    db_write("inventory")
    call_tool("wms_sync")


def fn_notify():
    call_tool("email_sender")
    db_query("orders")


def fn_aux():
    api_call("carrier_tracking")
    use_doc("return_policy")


workflow.name("retail_order")
workflow.entry("fetch_order")
workflow.add_node("fetch_order", "fn_fetch_order", next=["check_stock"])
workflow.add_node("check_stock", "fn_check_stock",
                  branch={"in_stock": ["pack"], "backorder": ["wait_supplier"]})
workflow.add_node("wait_supplier", "fn_wait_supplier",
                  branch={"received": ["pack"], "delayed": ["wait_supplier"]})
workflow.add_node("pack", "fn_pack", next=["ship"])
workflow.add_node("ship", "fn_ship",
                  branch={"ok": ["notify"], "damaged": ["refund"]})
workflow.add_node("refund", "fn_refund", next=["restock"])
workflow.add_node("restock", "fn_restock", next=["notify"])
workflow.add_node("notify", "fn_notify")
workflow.atomic("notify")
