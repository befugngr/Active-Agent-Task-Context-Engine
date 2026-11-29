# Lead Enrichment — recurring workflow (user-specified archetype).

def fn_new_signup():
    db_query("signups")
    use_prompt("sys:growth:role")

def fn_lookup_domain():
    api_call("enrichment_api")
    use_prompt("sys:growth:domain_rules")

def fn_pull_firmographics():
    api_call("firmographics_api")
    db_query("company_profiles")

def fn_score_icp():
    call_tool("icp_score")
    use_prompt("sys:growth:icp_definition")

def fn_write_crm():
    db_write("crm_contacts")
    call_tool("crm_write")
    use_prompt("sys:growth:crm_field_map")

def fn_assign_rep():
    db_query("rep_assignments")
    use_prompt("sys:growth:territory_rules")

workflow.name("rec_lead_enrichment")
workflow.entry("new_signup")
workflow.add_node("new_signup", "fn_new_signup", next=["lookup_domain"])
workflow.add_node("lookup_domain", "fn_lookup_domain", next=["pull_firmographics"])
workflow.add_node("pull_firmographics", "fn_pull_firmographics", next=["score_icp"])
workflow.add_node("score_icp", "fn_score_icp", next=["write_crm"])
workflow.add_node("write_crm", "fn_write_crm", next=["assign_rep"])
workflow.add_node("assign_rep", "fn_assign_rep")
workflow.atomic("write_crm")
