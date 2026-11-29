# Data-mutator agent: high write rate -> version churn, stale-content risk.
def fn_read_entity():
    db_query("inventory")


def fn_compute():
    db_query("inventory")
    call_tool("calc_engine")


def fn_reconcile():
    db_query("inventory")
    db_query("audit_log")
    api_call("erp_api")


def fn_write_entity():
    db_write("inventory")
    db_query("audit_log")


def fn_validate():
    db_query("inventory")
    call_tool("validator")


def fn_aux():
    api_call("erp_api")
    use_doc("data_dictionary")


workflow.name("data_mutator")
workflow.entry("read_entity")
workflow.add_node("read_entity", "fn_read_entity", next=["compute"])
workflow.add_node("compute", "fn_compute",
                  branch={"ok": ["write_entity"], "stale": ["reconcile"]})
workflow.add_node("reconcile", "fn_reconcile", next=["read_entity"])
workflow.add_node("write_entity", "fn_write_entity", next=["validate"])
workflow.add_node("validate", "fn_validate",
                  branch={"ok": ["read_entity"], "fail": ["reconcile"]})
workflow.atomic("write_entity")
