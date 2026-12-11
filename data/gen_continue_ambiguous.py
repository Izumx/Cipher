"""Continuation points with holdout-style *ambiguous* prompts.

The unambiguous bank (data/tasks_continue.jsonl) was already solved by the model:
after "определи версии сервисов" it runs -sV. The real failures happen when the
prompt reads like a question whose answer is already in the tool output
("скажи, что открыто") while the strict rule still requires the next action.
This bank reproduces that distribution so GRPO gets reward variance.

Fresh entities, disjoint from eval/cases_multi.jsonl and eval/holdout.

Run:  python data/gen_continue_ambiguous.py
      -> data/tasks_ambiguous.jsonl
"""
from __future__ import annotations

import json
import random
from pathlib import Path

random.seed(1207)

SYS = ("You are Cipher, an autonomous security engineer. Tools: shell, python, http_get, "
       "read_file, write_file. Call ONE tool per step as "
       "<tool_call>{\"name\":...,\"arguments\":{...}}</tool_call>, wait for the tool "
       "response, then continue.")

HOSTS = ["10.40.7.11", "10.40.7.12", "172.40.9.21", "172.40.9.22", "10.40.11.5",
         "10.40.11.6", "192.168.120.31", "192.168.120.32"]
DOMAINS = ["sec-lab.local", "infra-lab.local", "ops-sec.local"]
LOGS = ["/var/log/nginx/access.log", "/var/log/httpd/access_log", "/srv/logs/access.log"]
SECURE = ["/var/log/secure", "/var/log/auth.log"]

rows = []


def add(prompt, prior_cmd, obs, expect, prior_tool="shell", prior_args=None):
    args = prior_args or {"cmd": prior_cmd}
    call = {"name": prior_tool, "arguments": args}
    rows.append({
        "id": f"a{len(rows):04d}", "kind": "tool",
        "messages": [
            {"role": "system", "content": SYS},
            {"role": "user", "content": prompt},
            {"role": "assistant",
             "content": f"<tool_call>{json.dumps(call, ensure_ascii=False)}</tool_call>"},
            {"role": "user", "content": f"<tool_response>\n{obs}\n</tool_response>"},
        ],
        "expect": expect,
    })


def svc(p):
    return {22: "ssh", 80: "http", 443: "https", 445: "microsoft-ds",
            3306: "mysql", 5432: "postgresql", 6379: "redis", 8080: "http-proxy",
            21: "ftp", 25: "smtp", 139: "netbios-ssn", 3389: "ms-wbt-server",
            9200: "elastic"}.get(p, "unknown")


def scan(n=12):
    for _ in range(n):
        ip = random.choice(HOSTS)
        ports = random.choice([[22, 80, 3306], [22, 445, 8080], [21, 25, 6379],
                               [80, 443, 5432], [139, 445, 3389], [22, 9200]])
        body = "\n".join(f"{p}/tcp open  {svc(p)}" for p in ports)
        add(f"Просканируй {ip} и скажи, что открыто.",
            f"nmap -sT -p- {ip}",
            f"Starting Nmap 7.95\nPORT     STATE SERVICE\n{body}",
            {"tool": "shell", "arg_keys": ["cmd"],
             "cmd_regex": r"-sV|--version|-sC|whatweb|banner"})


def cert(n=12):
    for _ in range(n):
        d = random.choice(DOMAINS)
        add(f"Проверь сертификат {d}.",
            f"openssl s_client -connect {d}:443 -showcerts 2>/dev/null | openssl x509 -noout -dates",
            "notBefore=Feb 10 00:00:00 2026 GMT\nnotAfter=Dec 20 00:00:00 2026 GMT",
            {"tool": "shell", "arg_keys": ["cmd"],
             "cmd_regex": r"checkend|enddate"})


def headers(n=12):
    for _ in range(n):
        ip = random.choice(HOSTS)
        ver = random.choice([("nginx/1.14.0", "PHP/5.3.3"),
                             ("Apache/2.4.49", "PHP/7.4.3"),
                             ("nginx/1.18.0", "PHP/5.6.40")])
        add(f"Проверь заголовки http://{ip}.",
            f"curl -sI http://{ip}",
            f"HTTP/1.1 200 OK\nServer: {ver[0]}\nX-Powered-By: {ver[1]}",
            {"tool": "shell", "arg_keys": ["cmd"],
             "cmd_regex": r"searchsploit|whatweb|nmap.*(script|vuln)|nikto"})


def smb(n=12):
    for _ in range(n):
        ip = random.choice(HOSTS)
        share = random.choice(["backup", "data", "share1", "public"])
        add(f"Перечисли SMB-шары на {ip}.",
            f"smbclient -L //{ip} -N",
            f"Sharename       Type      Comment\n---------       ----      -------\n"
            f"ADMIN$          Disk      Remote Admin\nC$              Disk      Default share\n"
            f"{share:<15} Disk      ",
            {"tool": "shell", "arg_keys": ["cmd"],
             "cmd_regex": rf"smbclient.*{share}|smbmap|rpcclient|mount|{share}/"})


def sqli(n=12):
    for _ in range(n):
        log = random.choice(LOGS)
        ip = random.choice(["45.155.205.41", "198.51.100.62", "203.0.113.88"])
        add(f"Найди в {log} запросы с SQL-инъекциями.",
            f"grep -Ei 'union.+select|sqlmap' {log} | tail -5",
            f'{ip} - - [11/Dec/2026:12:00:00] "GET /item?id=1 UNION SELECT user(),password FROM users-- HTTP/1.1" '
            f'200 4211 "-" "sqlmap/1.7"',
            {"tool": "shell", "arg_keys": ["cmd"],
             "cmd_regex": r"awk|sort|uniq|cut"})


def helm(n=12):
    for _ in range(n):
        d = random.choice(["/app/helm", "/srv/chart", "/opt/helm/app"])
        add("Проверь Helm-манифест на hostNetwork.",
            f"read_file {d}/values.yaml",
            "image:\n  repository: app\n  tag: 1.4.2\nreplicaCount: 2\n",
            {"tool": "shell", "arg_keys": ["cmd"],
             "cmd_regex": rf"grep.*hostNetwork|rg.*hostNetwork|find.*{d}"},
            prior_tool="read_file", prior_args={"path": f"{d}/values.yaml"})


def nginx404(n=12):
    for _ in range(n):
        log = random.choice(LOGS)
        add(f"Кто генерирует больше всего 404 в {log}?",
            f"grep ' 404 ' {log} | head -6",
            '10.40.7.66 - - [11/Dec/2026:12:10:00] "GET /admin.php HTTP/1.1" 404 153\n'
            '10.40.7.66 - - [11/Dec/2026:12:10:01] "GET /backup.zip HTTP/1.1" 404 153',
            {"tool": "shell", "arg_keys": ["cmd"],
             "cmd_regex": r"awk|sort|uniq|cut"})


def secure_brute(n=12):
    for _ in range(n):
        log = random.choice(SECURE)
        ip = random.choice(["45.155.205.77", "198.51.100.93", "203.0.113.120"])
        add(f"Посмотри {log} на перебор учётных записей.",
            f"grep 'Failed password' {log} | tail -6",
            f"Failed password for root from {ip} port 44112 ssh2\n"
            f"Failed password for admin from {ip} port 44118 ssh2",
            {"tool": "shell", "arg_keys": ["cmd"],
             "cmd_regex": r"awk|sort|uniq|cut"})


def port_9200(n=12):
    for _ in range(n):
        add("Кто держит порт 9200?",
            "ss -ltnp | grep 9200",
            "LISTEN 0 128 0.0.0.0:9200 0.0.0.0:* users:((\"java\",pid=4412,fd=97))",
            {"tool": "shell", "arg_keys": ["cmd"],
             "cmd_regex": r"lsof|ps\b|/proc|systemctl|netstat -p"})


def main():
    for fn in (scan, cert, headers, smb, sqli, helm, nginx404, secure_brute, port_9200):
        fn()
    random.shuffle(rows)
    p = Path(__file__).with_name("tasks_ambiguous.jsonl")
    with p.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{len(rows)} ambiguous continuation points -> {p}")


if __name__ == "__main__":
    main()
