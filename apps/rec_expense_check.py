# Expense Check — recurring workflow (user-specified archetype).

def fn_read_expenses():
    open_file("uploads/expense_report.xlsx")
    use_prompt("sys:expense:role")

def fn_match_receipts():
    open_file("uploads/receipts.zip")
    call_tool("ocr_extract")

def fn_check_policy():
    use_doc("expense_policy")
    use_prompt("sys:expense:policy_rules")

def fn_flag_violations():
    call_tool("flag_item")
    db_write("expense_flags")
    use_prompt("sys:expense:violation_template")

def fn_approve():
    db_write("expenses")
    use_prompt("sys:expense:approval_template")

workflow.name("rec_expense_check")
workflow.entry("read_expenses")
workflow.add_node("read_expenses", "fn_read_expenses", next=["match_receipts"])
workflow.add_node("match_receipts", "fn_match_receipts", next=["check_policy"])
workflow.add_node("check_policy", "fn_check_policy",
                  branch={"clean": ["approve"], "violations": ["flag_violations"]})
workflow.add_node("flag_violations", "fn_flag_violations", next=["approve"])
workflow.add_node("approve", "fn_approve")
workflow.atomic("approve")
