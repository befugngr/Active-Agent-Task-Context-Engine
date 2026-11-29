# Invoice Processing — recurring workflow (user-specified archetype).

def fn_receive_pdf():
    open_file("uploads/invoice.pdf")
    use_prompt("sys:ap:role")

def fn_extract_fields():
    call_tool("ocr_extract")
    open_file("uploads/invoice.pdf")
    use_prompt("sys:ap:extraction_rules")

def fn_match_po():
    db_query("purchase_orders")
    call_tool("fuzzy_match")

def fn_check_approval():
    db_query("approval_rules")
    use_doc("approval_policy")

def fn_flag_exception():
    db_write("ap_exceptions")
    api_call("notify_api")
    use_prompt("sys:ap:exception_template")

def fn_post_accounting():
    db_write("ledger")
    call_tool("erp_post")
    use_prompt("sys:ap:posting_template")

def fn_notify_approver():
    api_call("notify_api")
    use_prompt("sys:ap:notification_template")

workflow.name("rec_invoice_processing")
workflow.entry("receive_pdf")
workflow.add_node("receive_pdf", "fn_receive_pdf", next=["extract_fields"])
workflow.add_node("extract_fields", "fn_extract_fields", next=["match_po"])
workflow.add_node("match_po", "fn_match_po",
                  branch={"matched": ["check_approval"], "no_match": ["flag_exception"]})
workflow.add_node("check_approval", "fn_check_approval",
                  branch={"approved": ["post_accounting"], "blocked": ["flag_exception"]})
workflow.add_node("flag_exception", "fn_flag_exception")
workflow.add_node("post_accounting", "fn_post_accounting", next=["notify_approver"])
workflow.add_node("notify_approver", "fn_notify_approver")
workflow.atomic("post_accounting")
