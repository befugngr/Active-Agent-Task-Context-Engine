# Ticket Triage — recurring workflow (user-specified archetype).

def fn_read_ticket():
    db_query("tickets")
    use_prompt("sys:triage:role")
    use_prompt("sys:triage:tone")

def fn_lookup_customer():
    db_query("customers")
    db_query("subscriptions")
    use_prompt("sys:triage:privacy")

def fn_check_history():
    db_query("recent_tickets")
    mem_block("customer_history")
    use_doc("support_playbook")

def fn_classify():
    call_tool("classify_intent")
    use_prompt("sys:triage:classification_rules")

def fn_set_priority():
    call_tool("tag_ticket")
    use_prompt("sys:triage:priority_matrix")

def fn_route_general():
    db_write("tickets")
    use_prompt("sys:triage:routing_general")
    api_call("crm_api")

def fn_route_billing():
    db_write("tickets")
    use_doc("billing_escalation_matrix")

def fn_route_technical():
    db_write("tickets")
    use_doc("tech_escalation_matrix")

workflow.name("rec_ticket_triage")
workflow.entry("read_ticket")
workflow.add_node("read_ticket", "fn_read_ticket", next=["lookup_customer"])
workflow.add_node("lookup_customer", "fn_lookup_customer", next=["check_history"])
workflow.add_node("check_history", "fn_check_history", next=["classify"])
workflow.add_node("classify", "fn_classify",
                  branch={"general": ["set_priority"], "billing": ["set_priority"],
                          "technical": ["set_priority"]})
workflow.add_node("set_priority", "fn_set_priority",
                  branch={"general": ["route_general"], "billing": ["route_billing"],
                          "technical": ["route_technical"]})
workflow.add_node("route_general", "fn_route_general")
workflow.add_node("route_billing", "fn_route_billing")
workflow.add_node("route_technical", "fn_route_technical")
workflow.atomic("route_general", "route_billing", "route_technical")
