# Pipeline Failure — recurring workflow (user-specified archetype).

def fn_alert_fired():
    db_query("alerts")
    use_prompt("sys:sre:role")

def fn_fetch_logs():
    db_query("job_logs")
    use_doc("runbook_index")

def fn_match_error():
    mem_block("known_errors")
    use_doc("failure_playbook")

def fn_apply_fix():
    call_tool("restart_job")
    db_write("jobs")
    use_prompt("sys:sre:fix_checklist")

def fn_escalate():
    api_call("pager_api")
    use_prompt("sys:sre:escalation_template")

def fn_post_incident():
    db_write("incidents")
    use_prompt("sys:sre:incident_template")

workflow.name("rec_pipeline_failure")
workflow.entry("alert_fired")
workflow.add_node("alert_fired", "fn_alert_fired", next=["fetch_logs"])
workflow.add_node("fetch_logs", "fn_fetch_logs", next=["match_error"])
workflow.add_node("match_error", "fn_match_error",
                  branch={"known": ["apply_fix"], "unknown": ["escalate"]})
workflow.add_node("apply_fix", "fn_apply_fix", next=["post_incident"])
workflow.add_node("escalate", "fn_escalate", next=["post_incident"])
workflow.add_node("post_incident", "fn_post_incident")
workflow.atomic("post_incident")
