# Healthcare intake agent (vertical: Healthcare). HITL gates, long pauses.
def fn_greet():
    use_prompt("intake_greeting")
    db_query("patients")


def fn_collect_history():
    db_query("patients")
    mem_block("patient_prefs")
    use_doc("care_guidelines")


def fn_triage():
    use_prompt("triage_rules")
    db_query("patients")


def fn_escalate_doctor():
    call_tool("pager")
    use_prompt("escalation_note")
    db_query("patients")


def fn_order_labs():
    api_call("lis_system")
    db_write("lab_orders")


def fn_review_results():
    db_query("lab_results")
    use_doc("care_guidelines")


def fn_schedule():
    api_call("sched_system")
    db_query("appointments")


def fn_summarize():
    use_prompt("summary_template")
    db_query("patients")


def fn_aux():
    use_doc("hipaa_notice")
    mem_block("patient_prefs")


workflow.name("health_intake")
workflow.entry("greet")
workflow.add_node("greet", "fn_greet", next=["collect_history"])
workflow.add_node("collect_history", "fn_collect_history", next=["triage"])
workflow.add_node("triage", "fn_triage",
                  branch={"routine": ["schedule"], "urgent": ["escalate_doctor"]})
workflow.add_node("escalate_doctor", "fn_escalate_doctor",
                  branch={"approve": ["order_labs"], "deny": ["schedule"]})
workflow.add_node("order_labs", "fn_order_labs", next=["review_results"])
workflow.add_node("review_results", "fn_review_results", next=["summarize"])
workflow.add_node("schedule", "fn_schedule", next=["summarize"])
workflow.add_node("summarize", "fn_summarize")
workflow.atomic("order_labs", "summarize")
