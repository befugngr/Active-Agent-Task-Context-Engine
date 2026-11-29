# Order Status — recurring workflow (user-specified archetype).

def fn_lookup_order():
    db_query("orders")
    db_query("customers")
    use_prompt("sys:retail:role")

def fn_fetch_tracking():
    api_call("carrier_tracking")
    use_prompt("sys:retail:eta_rules")

def fn_reply_status():
    use_prompt("sys:retail:status_reply_template")
    mem_block("customer_context")

workflow.name("rec_order_status")
workflow.entry("lookup_order")
workflow.add_node("lookup_order", "fn_lookup_order", next=["fetch_tracking"])
workflow.add_node("fetch_tracking", "fn_fetch_tracking", next=["reply_status"])
workflow.add_node("reply_status", "fn_reply_status")
