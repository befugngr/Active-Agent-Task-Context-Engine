# Password Reset — recurring workflow (user-specified archetype).

def fn_verify_identity():
    db_query("accounts")
    call_tool("id_verify")
    use_prompt("sys:helpdesk:verify_script")

def fn_lookup_account():
    db_query("accounts")
    use_prompt("sys:helpdesk:privacy")

def fn_check_lock():
    db_query("lock_status")
    use_doc("account_policy")

def fn_escalate_security():
    db_write("security_cases")
    use_prompt("sys:helpdesk:security_template")

def fn_trigger_reset():
    api_call("auth_api")
    call_tool("reset_trigger")
    use_prompt("sys:helpdesk:reset_script")

def fn_confirm():
    api_call("notify_api")
    use_prompt("sys:helpdesk:confirm_template")

workflow.name("rec_password_reset")
workflow.entry("verify_identity")
workflow.add_node("verify_identity", "fn_verify_identity", next=["lookup_account"])
workflow.add_node("lookup_account", "fn_lookup_account", next=["check_lock"])
workflow.add_node("check_lock", "fn_check_lock",
                  branch={"unlocked": ["trigger_reset"], "locked_hard": ["escalate_security"]})
workflow.add_node("escalate_security", "fn_escalate_security")
workflow.add_node("trigger_reset", "fn_trigger_reset", next=["confirm"])
workflow.add_node("confirm", "fn_confirm")
workflow.atomic("trigger_reset")
