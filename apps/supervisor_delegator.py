# Supervisor/delegator agent (multi-agent delegation loops, context handoffs).
def fn_intake():
    use_prompt("intake_greeting")
    db_query("tasks")


def fn_route():
    db_query("tasks")
    use_prompt("routing_rules")


def fn_delegate_research():
    call_tool("web_search")
    use_doc("research_brief")
    mem_block("handoff_summary")


def fn_delegate_coder():
    call_tool("code_exec")
    open_file("repo/entry.py")
    mem_block("handoff_summary")


def fn_delegate_analyst():
    db_query("analytics")
    call_tool("sql_runner")
    mem_block("handoff_summary")


def fn_merge():
    mem_block("handoff_summary")
    use_prompt("merge_template")


def fn_review():
    use_prompt("review_rubric")
    db_query("tasks")


def fn_deliver():
    call_tool("email_sender")
    db_write("tasks")


def fn_aux():
    use_doc("style_guide")
    api_call("jira_api")


workflow.name("supervisor_delegator")
workflow.entry("intake")
workflow.add_node("intake", "fn_intake", next=["route"])
workflow.add_node("route", "fn_route",
                  branch={"research": ["delegate_research"], "code": ["delegate_coder"],
                          "data": ["delegate_analyst"]})
workflow.add_node("delegate_research", "fn_delegate_research", next=["merge"])
workflow.add_node("delegate_coder", "fn_delegate_coder", next=["merge"])
workflow.add_node("delegate_analyst", "fn_delegate_analyst", next=["merge"])
workflow.add_node("merge", "fn_merge", next=["review"])
workflow.add_node("review", "fn_review",
                  branch={"ok": ["deliver"], "redo": ["route"]})
workflow.add_node("deliver", "fn_deliver")
workflow.atomic("merge", "review")
