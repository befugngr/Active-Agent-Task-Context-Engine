# Weekly Reporting — recurring workflow (user-specified archetype).

def fn_query_metrics():
    db_query("metrics")
    use_prompt("sys:reporting:role")

def fn_compare_prior():
    db_query("metrics_history")
    call_tool("compare")

def fn_pull_movers():
    db_query("movers")
    use_doc("metric_definitions")

def fn_fill_template():
    use_prompt("sys:reporting:report_template")
    call_tool("doc_render")

def fn_send_slack():
    api_call("slack_api")
    use_prompt("sys:reporting:slack_format")

workflow.name("rec_weekly_reporting")
workflow.entry("query_metrics")
workflow.add_node("query_metrics", "fn_query_metrics", next=["compare_prior"])
workflow.add_node("compare_prior", "fn_compare_prior", next=["pull_movers"])
workflow.add_node("pull_movers", "fn_pull_movers", next=["fill_template"])
workflow.add_node("fill_template", "fn_fill_template", next=["send_slack"])
workflow.add_node("send_slack", "fn_send_slack")
workflow.atomic("send_slack")
