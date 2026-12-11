"""Check that every continuation reward regex is satisfiable (and repeats aren't).

Run:  python data/check_continue.py
"""
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "train"))
from verifier import check_expect  # noqa: E402

CANDS = [
    "nmap -sV -p22,80 10.0.0.1",
    "openssl x509 -noout -checkend 86400",
    "openssl x509 -noout -enddate",
    "searchsploit nginx 1.14",
    "http_get http://x/backup/",
    "smbclient //h/backup -N -c ls",
    "smbclient //h/data -N -c ls",
    "smbclient //h/share1 -N -c ls",
    'rpcclient -U "" -N h -c enumdomusers',
    'ldapsearch -x -H ldap://h -s base -b ""',
    "grep Failed /var/log/auth.log | awk '{print $11}' | sort | uniq -c",
    "awk '{print $7}' /var/log/nginx/access.log | sort | uniq -c",
    "write_file /k8s/api.yaml content",
    "write_file /etc/ssh/sshd_config content",
    "write_file /srv/Dockerfile content",
    "grep -rEi password /srv/repo",
    "awk -F: '{print $1}' /etc/shadow",
    "find / -perm -4000 -type f",
    "python3 -c 'import base64' jwt decode",
    "redis-cli -h h info",
    "curl -H 'X-Forwarded-For: 127.0.0.1' http://h/admin/",
    "tar -tzf /var/backups/db.tar.gz",
    "grep -rEl eval /var/www",
]


PATHS = ["/k8s/api.yaml", "/manifests/web.yaml", "/deploy/job.yaml",
         "/etc/ssh/sshd_config", "/srv/Dockerfile", "/app/Dockerfile",
         "/opt/api/Dockerfile", "/srv/web/Dockerfile"]
URLS = ["http://h/backup/", "http://h/uploads/", "http://h/files/",
        "http://h/old/", "http://10.30.5.21/backup"]


def main():
    rows = [json.loads(l) for l in open(ROOT / "data" / "tasks_continue.jsonl",
                                        encoding="utf-8") if l.strip()]
    miss, repeats = Counter(), []
    for r in rows:
        exp = r["expect"]
        for (k, cands) in (("cmd_regex", CANDS), ("path_regex", PATHS),
                           ("url_regex", URLS)):
            rx = exp.get(k)
            if rx and not any(re.search(rx, c, re.I) for c in cands):
                miss[rx] += 1
        prev = r["messages"][2]["content"]
        ok, _ = check_expect(prev, exp)
        if ok:
            repeats.append(r["id"])
    print(f"rows {len(rows)}; unsatisfiable regexes: {dict(miss) or 'none'}")
    print(f"repeats accepted: {repeats or 'none'}")


if __name__ == "__main__":
    main()
