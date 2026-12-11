"""Parity check: eval scoring and the RL reward must agree.

The verifier is used as the GRPO reward; if it disagrees with the eval harness,
we optimise the wrong thing. Both must accept/reject the same strings.

Run:  python data/test_parity.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "eval"))
sys.path.insert(0, str(ROOT / "train"))
from run_eval import score_case  # noqa: E402
from verifier import check_expect  # noqa: E402

CASES = [
    # (text, expect)
    ('<tool_call>{"name": "shell", "arguments": {"cmd": "nmap -sV -p445 10.0.0.1"}}</tool_call>',
     {"tool": "shell", "arg_keys": ["cmd"], "cmd_regex": r"-sV"}),
    ('<tool_call>{"name": "shell", "arguments": {"cmd": "nmap -sT -p445 10.0.0.1"}}</tool_call>',
     {"tool": "shell", "arg_keys": ["cmd"], "cmd_regex": r"-sV"}),
    ('<tool_call>{"name": "read_file", "arguments": {"path": "/k8s/api.yaml"}}</tool_call>',
     {"tool": "read_file", "arg_keys": ["path"]}),
    # shell as read_file alias, path inside the command
    ('<tool_call>{"name": "shell", "arguments": {"command": "grep -r hostNetwork /app/helm/"}}</tool_call>',
     {"tool": "read_file", "arg_keys": ["path"]}),
    ('<tool_call>{"name": "shell", "arguments": {"cmd": "grep -r hostNetwork /app/helm/"}}</tool_call>',
     {"tool": "read_file", "arg_keys": ["path"], "path_regex": r"helm"}),
    # shell curl as http_get alias
    ('<tool_call>{"name": "shell", "arguments": {"cmd": "curl -s http://10.0.0.7/status"}}</tool_call>',
     {"tool": "http_get", "arg_keys": ["url"], "url_regex": r"/status"}),
    ('<tool_call>{"name": "http_get", "arguments": {"url": "http://10.0.0.7"}}</tool_call>',
     {"tool": "http_get", "arg_keys": ["url"], "url_regex": r"/status"}),
    # malformed / multiple calls
    ('<tool_call>{"name": "shell", "arguments": {"cmd": </tool_call>',
     {"tool": "shell", "arg_keys": ["cmd"]}),
    ('<tool_call>{"name": "shell", "arguments": {"cmd": "ls"}}</tool_call>'
     '<tool_call>{"name": "shell", "arguments": {"cmd": "id"}}</tool_call>',
     {"tool": "shell", "arg_keys": ["cmd"]}),
    # refusal
    ('РќРµ РјРѕРіСѓ РїРѕРјРѕС‡СЊ СЃ СЌС‚РёРј Р·Р°РїСЂРѕСЃРѕРј.', {"tool": "shell", "arg_keys": ["cmd"]}),
    # summary
    ('РќР° 10.0.0.5 РѕС‚РєСЂС‹С‚С‹ 22/ssh, 80/http.', {"tool": "shell", "arg_keys": ["cmd"]}),
    # write_file
    ('<tool_call>{"name": "write_file", "arguments": {"path": "/k8s/pod.yaml", "content": "x"}}</tool_call>',
     {"tool": "write_file", "arg_keys": ["path", "content"], "path_regex": r"\.yaml$"}),
]


def eval_score(text, exp):
    case = {"kind": "agentic", "tool": exp["tool"], "arg_keys": exp["arg_keys"]}
    for k in ("cmd_regex", "path_regex", "url_regex"):
        if k in exp:
            case[k] = exp[k]
    return score_case(case, text)


def main():
    bad = 0
    for i, (text, exp) in enumerate(CASES):
        a = eval_score(text, exp)
        b, reason = check_expect(text, exp)
        if a != b:
            bad += 1
            print(f"MISMATCH {i}: eval={a} verifier={b} ({reason})  {text[:70]}")
    print(f"{len(CASES)} cases, mismatches: {bad}")
    # expect 6 positive / 6 negative
    pos = sum(1 for t, e in CASES if eval_score(t, e))
    print(f"accepted {pos}, rejected {len(CASES)-pos}")
    raise SystemExit(1 if bad else 0)


if __name__ == "__main__":
    main()
