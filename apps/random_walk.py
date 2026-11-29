# Random-walk agent: unstructured worst case (hub-and-spoke, no pattern).
def fn_hub():
    use_prompt("generic_router")
    db_query("scratchpad")


def fn_a():
    db_query("table_a")
    call_tool("tool_a1")
    call_tool("tool_a2")


def fn_b():
    open_file("blob/b.json")
    api_call("svc_b")


def fn_c():
    use_doc("doc_c")
    call_tool("tool_c")


def fn_d():
    db_query("table_d")
    mem_block("notes_d")


def fn_e():
    call_tool("tool_e1")
    api_call("svc_e")


def fn_aux():
    use_doc("doc_f")
    use_doc("doc_g")


workflow.name("random_walk")
workflow.entry("hub")
workflow.add_node("hub", "fn_hub",
                  branch={"a": ["a"], "b": ["b"], "c": ["c"], "d": ["d"], "e": ["e"]})
workflow.add_node("a", "fn_a", next=["hub"])
workflow.add_node("b", "fn_b", next=["hub"])
workflow.add_node("c", "fn_c", next=["hub"])
workflow.add_node("d", "fn_d", next=["hub"])
workflow.add_node("e", "fn_e", next=["hub"])
workflow.atomic("a", "c", "e")
