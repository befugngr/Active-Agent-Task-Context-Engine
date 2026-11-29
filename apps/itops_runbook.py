# IT Ops incident runbook agent (vertical: IT/Tech).
# Static-analysis artifact: parsed by jit_engine.mesh.crawl (AST), never imported.
def fn_collect():
    db_query("incidents")
    open_file("/var/log/app.log")
    call_tool("ssh_exec")


def fn_diagnose():
    use_prompt("runbook_v3")
    call_tool("log_search")
    db_query("hosts")


def fn_apply_fix():
    call_tool("k8s_restart")
    db_write("incidents")
    call_tool("ssh_exec")


def fn_verify():
    db_query("incidents")
    call_tool("health_check")


def fn_rollback_change():
    call_tool("k8s_restart")
    db_write("incidents")


def fn_escalate():
    call_tool("pager")
    use_prompt("escalation_template")
    db_write("incidents")


def fn_close():
    db_write("incidents")
    use_prompt("summary_template")


def fn_aux():  # auxiliary assets: pulled in ad hoc by the agent (undeclared needs)
    use_doc("runbook_pdf_full")
    mem_block("env_topology")


workflow.name("itops_runbook")
workflow.entry("collect")
workflow.add_node("collect", "fn_collect", next=["diagnose"])
workflow.add_node("diagnose", "fn_diagnose",
                  branch={"ok": ["apply_fix"], "retry": ["collect"], "fail": ["escalate"]})
workflow.add_node("apply_fix", "fn_apply_fix",
                  branch={"ok": ["verify"], "retry": ["diagnose"]})
workflow.add_node("verify", "fn_verify",
                  branch={"ok": ["close"], "fail": ["rollback_change"]})
workflow.add_node("rollback_change", "fn_rollback_change", next=["verify"])
workflow.add_node("escalate", "fn_escalate", next=["close"])
workflow.add_node("close", "fn_close")
workflow.atomic("verify", "close")
