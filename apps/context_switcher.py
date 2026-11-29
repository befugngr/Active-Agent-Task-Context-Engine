# Context-switcher agent: adversarial rapid task switching between 3 chains.
def fn_a1():
    db_query("orders")
    use_prompt("task_a")


def fn_a2():
    db_query("orders")
    db_query("inventory")


def fn_a3():
    db_write("orders")
    call_tool("email_sender")


def fn_a4():
    use_prompt("summary_template")
    db_query("orders")


def fn_b1():
    db_query("tickets")
    use_prompt("task_b")


def fn_b2():
    open_file("/var/log/ticket.log")
    call_tool("ssh_exec")


def fn_b3():
    db_write("tickets")
    use_prompt("resolution_template")


def fn_b4():
    use_prompt("summary_template")
    db_query("tickets")


def fn_c1():
    db_query("invoices")
    use_prompt("task_c")


def fn_c2():
    db_query("invoices")
    call_tool("fx_convert")


def fn_c3():
    db_write("invoices")
    call_tool("email_sender")


def fn_c4():
    use_prompt("summary_template")
    db_query("invoices")


def fn_aux():
    mem_block("task_notes")
    use_doc("ops_handbook")


workflow.name("context_switcher")
workflow.entry("a1")
workflow.add_node("a1", "fn_a1", branch={"continue": ["a2"], "switch": ["b1", "c1"]})
workflow.add_node("a2", "fn_a2", branch={"continue": ["a3"], "switch": ["b1", "c1"]})
workflow.add_node("a3", "fn_a3", branch={"continue": ["a4"], "switch": ["b1", "c1"]})
workflow.add_node("a4", "fn_a4", branch={"continue": ["a1"], "switch": ["b1", "c1"]})
workflow.add_node("b1", "fn_b1", branch={"continue": ["b2"], "switch": ["a1", "c1"]})
workflow.add_node("b2", "fn_b2", branch={"continue": ["b3"], "switch": ["a1", "c1"]})
workflow.add_node("b3", "fn_b3", branch={"continue": ["b4"], "switch": ["a1", "c1"]})
workflow.add_node("b4", "fn_b4", branch={"continue": ["b1"], "switch": ["a1", "c1"]})
workflow.add_node("c1", "fn_c1", branch={"continue": ["c2"], "switch": ["a1", "b1"]})
workflow.add_node("c2", "fn_c2", branch={"continue": ["c3"], "switch": ["a1", "b1"]})
workflow.add_node("c3", "fn_c3", branch={"continue": ["c4"], "switch": ["a1", "b1"]})
workflow.add_node("c4", "fn_c4", branch={"continue": ["c1"], "switch": ["a1", "b1"]})
workflow.atomic("a3", "b3", "c3")
