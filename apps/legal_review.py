# Legal contract review agent (vertical: Legal). Heavy docs, sticky carryovers.
def fn_load_contract():
    use_doc("contract_full")
    db_query("contracts")


def fn_clause_scan():
    use_doc("contract_full")
    call_tool("clause_extractor")


def fn_check_confidentiality():
    use_doc("precedent_nda")
    use_doc("contract_full")


def fn_check_liability():
    use_doc("precedent_msa")
    use_doc("contract_full")


def fn_check_data_processing():
    use_doc("statutes_privacy")
    use_doc("contract_full")


def fn_risk_score():
    use_prompt("risk_rubric")
    use_doc("contract_full")


def fn_summarize():
    use_prompt("summary_template")
    use_doc("contract_full")


def fn_redraft():
    use_doc("contract_full")
    call_tool("clause_extractor")
    db_write("contracts")


def fn_file_opinion():
    db_write("legal_opinions")
    use_doc("contract_full")


def fn_aux():
    use_doc("precedent_dpa")
    mem_block("counsel_notes")


workflow.name("legal_review")
workflow.entry("load_contract")
workflow.add_node("load_contract", "fn_load_contract", next=["clause_scan"])
workflow.add_node("clause_scan", "fn_clause_scan",
                  branch={"nda": ["check_confidentiality"], "msa": ["check_liability"],
                          "dpa": ["check_data_processing"]})
workflow.add_node("check_confidentiality", "fn_check_confidentiality", next=["risk_score"])
workflow.add_node("check_liability", "fn_check_liability", next=["risk_score"])
workflow.add_node("check_data_processing", "fn_check_data_processing", next=["risk_score"])
workflow.add_node("risk_score", "fn_risk_score", next=["summarize"])
workflow.add_node("summarize", "fn_summarize",
                  branch={"approve": ["file_opinion"], "revise": ["redraft"]})
workflow.add_node("redraft", "fn_redraft", next=["clause_scan"])
workflow.add_node("file_opinion", "fn_file_opinion")
workflow.atomic("summarize", "file_opinion", "redraft")
