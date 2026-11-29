# Appointment — recurring workflow (user-specified archetype).

def fn_check_calendar():
    api_call("calendar_api")
    db_query("provider_schedule")
    use_prompt("sys:sched:role")

def fn_offer_slots():
    use_prompt("sys:sched:offer_template")
    db_query("provider_schedule")

def fn_book():
    api_call("calendar_api")
    db_write("appointments")
    use_prompt("sys:sched:booking_rules")

def fn_send_confirmation():
    api_call("notify_api")
    use_prompt("sys:sched:confirm_template")

workflow.name("rec_appointment")
workflow.entry("check_calendar")
workflow.add_node("check_calendar", "fn_check_calendar", next=["offer_slots"])
workflow.add_node("offer_slots", "fn_offer_slots", next=["book"])
workflow.add_node("book", "fn_book", next=["send_confirmation"])
workflow.add_node("send_confirmation", "fn_send_confirmation")
workflow.atomic("book")
