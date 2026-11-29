# fin_recon DRIFT VARIANT (v2): new node + changed branch — used only by the
# forward drift test. Detected via source_hash mismatch -> mesh rebuild +
# tenant-stats quarantine.
def fn_load():
    open_file("uploads/statement.csv")
    db_query("bank_statements")


def fn_parse():
    call_tool("parse_pdf")
    open_file("uploads/statement.csv")


def fn_normalize():
    db_query("chart_of_accounts")
    call_tool("fx_convert")


def fn_enrich():  # NEW NODE in v2
    api_call("sanctions_screening")
    db_query("counterparties")


def fn_match():
    db_query("bank_statements")
    db_query("ledger")
    call_tool("fuzzy_match")


def fn_investigate():
    db_query("ledger")
    use_doc("gaap_guide")
    call_tool("fuzzy_match")


def fn_flag_fraud():
    call_tool("case_mgmt")
    db_write("fraud_cases")
    use_prompt("fraud_report_template")


def fn_post():
    db_write("ledger")
    db_query("ledger")


def fn_report():
    db_write("recon_reports")
    use_prompt("summary_template")


def fn_aux():
    api_call("fx_rates_api")
    use_doc("sox_controls")


workflow.name("fin_recon_v2")
workflow.entry("load")
workflow.add_node("load", "fn_load", next=["parse"])
workflow.add_node("parse", "fn_parse",
                  branch={"ok": ["normalize"], "retry": ["parse"]})
workflow.add_node("normalize", "fn_normalize",
                  branch={"ok": ["enrich"], "skip": ["match"]})  # CHANGED BRANCH
workflow.add_node("enrich", "fn_enrich", next=["match"])
workflow.add_node("match", "fn_match",
                  branch={"matched": ["post"], "mismatch": ["investigate"],
                          "error": ["parse"]})
workflow.add_node("investigate", "fn_investigate",
                  branch={"resolved": ["post"], "fraud": ["flag_fraud"]})
workflow.add_node("flag_fraud", "fn_flag_fraud", next=["report"])
workflow.add_node("post", "fn_post", next=["report"])
workflow.add_node("report", "fn_report")
workflow.atomic("report", "post")
