# Pr Review — recurring workflow (user-specified archetype).

def fn_fetch_diff():
    api_call("git_api")
    use_prompt("sys:review:role")

def fn_run_linters():
    call_tool("run_lint")
    use_doc("lint_config")

def fn_run_tests():
    call_tool("run_tests")
    use_doc("ci_policies")

def fn_check_codeowners():
    use_doc("codeowners")
    db_query("repo_files")

def fn_check_missing_tests():
    call_tool("coverage_check")
    use_prompt("sys:review:test_policy")

def fn_post_summary():
    api_call("git_api")
    use_prompt("sys:review:summary_template")

workflow.name("rec_pr_review")
workflow.entry("fetch_diff")
workflow.add_node("fetch_diff", "fn_fetch_diff", next=["run_linters"])
workflow.add_node("run_linters", "fn_run_linters", next=["run_tests"])
workflow.add_node("run_tests", "fn_run_tests", next=["check_codeowners"])
workflow.add_node("check_codeowners", "fn_check_codeowners", next=["check_missing_tests"])
workflow.add_node("check_missing_tests", "fn_check_missing_tests",
                  branch={"clean": ["post_summary"], "gaps": ["post_summary"]})
workflow.add_node("post_summary", "fn_post_summary")
workflow.atomic("post_summary")
