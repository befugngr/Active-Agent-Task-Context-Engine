# Manufacturing incident agent (vertical: Manufacturing). Rare failure paths.
def fn_sensor_alert():
    api_call("mes_plc")
    db_query("sensor_readings")


def fn_assess():
    db_query("sensor_readings")
    use_doc("sop_incident")
    call_tool("scada_query")


def fn_shutdown_line():
    api_call("mes_plc")
    db_write("maintenance_log")


def fn_dispatch_tech():
    call_tool("pager")
    db_query("maintenance_log")
    use_doc("sop_incident")


def fn_restart_line():
    api_call("mes_plc")
    db_write("maintenance_log")


def fn_escalate_safety():
    call_tool("pager")
    use_doc("safety_manual")
    db_write("safety_incidents")


def fn_log_and_monitor():
    db_write("maintenance_log")
    db_query("sensor_readings")


def fn_aux():
    use_doc("safety_manual")
    open_file("specs/equipment_manual.pdf")


workflow.name("mfg_incident")
workflow.entry("sensor_alert")
workflow.add_node("sensor_alert", "fn_sensor_alert", next=["assess"])
workflow.add_node("assess", "fn_assess",
                  branch={"minor": ["log_and_monitor"], "major": ["shutdown_line"]})
workflow.add_node("shutdown_line", "fn_shutdown_line", next=["dispatch_tech"])
workflow.add_node("dispatch_tech", "fn_dispatch_tech",
                  branch={"fixed": ["restart_line"], "unsafe": ["escalate_safety"]})
workflow.add_node("restart_line", "fn_restart_line", next=["log_and_monitor"])
workflow.add_node("escalate_safety", "fn_escalate_safety", next=["log_and_monitor"])
workflow.add_node("log_and_monitor", "fn_log_and_monitor")
workflow.atomic("escalate_safety")
