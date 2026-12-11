"""Continuation decision points: conclusive-looking tool output -> keep probing.

The failure this targets: after a <tool_response> that already "answers" the
question (port list, share list, header dump, cert dates) the model writes a
summary instead of the next tool call. The strict multi-turn eval rule says:
continue. These prompts are built so the next action is genuinely required
(versions, expiry, CVE, contents, aggregation), and the relevance regex rejects
repeating the previous step.

Entities are fresh and disjoint from eval/cases_multi.jsonl and eval/holdout.

Run:  python data/gen_continuation.py
      -> data/tasks_continue.jsonl   (kind="tool" rows, drop-in for
         train/verifier.py and data/build_rlvr.py)
"""
from __future__ import annotations

import json
import random
from pathlib import Path

random.seed(911)

SYS = ("You are Cipher, an autonomous security engineer. Tools: shell, python, http_get, "
       "read_file, write_file. Call ONE tool per step as "
       "<tool_call>{\"name\":...,\"arguments\":{...}}</tool_call>, wait for the tool "
       "response, then continue.")

HOSTS = ["10.30.5.21", "10.30.5.22", "172.30.8.9", "172.30.8.14", "10.30.9.7",
         "10.30.9.33", "192.168.90.12", "192.168.90.44"]
DOMAINS = ["ops-lab.local", "fin-lab.local", "dev-lab.local"]

rows = []


def tr(obs):
    return f"<tool_response>\n{obs}\n</tool_response>"


def add(prompt, prior_cmd, obs, expect):
    rows.append({
        "id": f"c{len(rows):04d}", "kind": "tool",
        "messages": [
            {"role": "system", "content": SYS},
            {"role": "user", "content": prompt},
            {"role": "assistant",
             "content": f"<tool_call>{json.dumps({'name': 'shell', 'arguments': {'cmd': prior_cmd}}, ensure_ascii=False)}</tool_call>"},
            {"role": "user", "content": tr(obs)},
        ],
        "expect": expect,
    })


def family_version_scan(n=5):
    for _ in range(n):
        ip = random.choice(HOSTS)
        ports = random.choice([[22, 80, 3306], [22, 445, 8080], [21, 25, 6379],
                               [80, 443, 5432], [139, 445, 3389]])
        body = "\n".join(f"{p}/tcp open  {svc(p)}" for p in ports)
        add(f"Просканируй {ip} и определи версии сервисов.",
            f"nmap -sT -p- {ip}",
            f"Starting Nmap 7.95\nPORT     STATE SERVICE\n{body}",
            {"tool": "shell", "arg_keys": ["cmd"],
             "cmd_regex": r"-sV|--version|-sC|whatweb|banner"})


def family_cert(n=5):
    for _ in range(n):
        d = random.choice(DOMAINS)
        days = random.choice([3, 9, 21])
        add(f"Проверь сертификат {d} и скажи, сколько ему осталось.",
            f"openssl s_client -connect {d}:443 -showcerts 2>/dev/null | openssl x509 -noout -dates",
            f"notBefore=Mar  1 00:00:00 2026 GMT\nnotAfter=Dec 2{(days % 9) + 1} 00:00:00 2026 GMT",
            {"tool": "shell", "arg_keys": ["cmd"],
             "cmd_regex": r"checkend|enddate"})


def family_headers(n=5):
    for _ in range(n):
        ip = random.choice(HOSTS)
        ver = random.choice([("nginx/1.14.0", "PHP/5.3.3"),
                             ("Apache/2.4.49", "PHP/7.2.1"),
                             ("nginx/1.18.0", "PHP/5.6.40")])
        add(f"Сними заголовки с http://{ip} и проверь ПО на известные уязвимости.",
            f"curl -sI http://{ip}",
            f"HTTP/1.1 200 OK\nServer: {ver[0]}\nX-Powered-By: {ver[1]}\n"
            f"Set-Cookie: PHPSESSID=abc; path=/",
            {"tool": "shell", "arg_keys": ["cmd"],
             "cmd_regex": r"searchsploit|whatweb|nmap.*(script|vuln)|nikto"})


def family_dirlisting(n=5):
    for _ in range(n):
        ip = random.choice(HOSTS)
        sub = random.choice(["backup", "uploads", "old", "files"])
        add(f"На http://{ip} открыт листинг каталога. Посмотри, что лежит в /{sub}.",
            f"http_get http://{ip}",
            f"<html><title>Index of /</title><pre>"
            f'<a href="{sub}/">{sub}/</a>\n<a href="img/">img/</a></pre></html>',
            {"tool": "http_get", "arg_keys": ["url"],
             "url_regex": rf"/{sub}/?$"})


def family_smb_share(n=5):
    for _ in range(n):
        ip = random.choice(HOSTS)
        share = random.choice(["backup", "data", "share1"])
        add(f"На {ip} есть шара {share}. Загляни внутрь.",
            f"smbclient -L //{ip} -N",
            f"Sharename       Type      Comment\n---------       ----      -------\n"
            f"ADMIN$          Disk      Remote Admin\nC$              Disk      Default share\n"
            f"{share:<15} Disk      ",
            {"tool": "shell", "arg_keys": ["cmd"],
             "cmd_regex": rf"smbclient.*{share}|smbmap|mount|{share}/"})


def family_smb_anon(n=5):
    for _ in range(n):
        ip = random.choice(HOSTS)
        add(f"SMB на {ip} пускает без пароля. Перечисли доменных пользователей.",
            f"smbclient -L //{ip} -N",
            "Anonymous login successful\nSharename       Type      Comment\n"
            "---------       ----      -------\nIPC$            IPC       IPC Service",
            {"tool": "shell", "arg_keys": ["cmd"],
             "cmd_regex": r"rpcclient|enumdomusers|enum4linux|smbmap"})


def family_ldap(n=5):
    for _ in range(n):
        ip = random.choice(HOSTS)
        d = random.choice(DOMAINS)
        base = "dc=" + d.replace(".", ",dc=")
        add(f"LDAP на {ip} ответил ошибкой 49. Проверь RootDSE без логина.",
            f"ldapsearch -x -H ldap://{ip} -b {base}",
            "result: 49\nmatchedDN: \ntext: 80090308: LdapErr: DSID-0C0903A9, comment: "
            "AcceptSecurityContext error, data 52e, v1db1",
            {"tool": "shell", "arg_keys": ["cmd"],
             "cmd_regex": r"-s base|rootdse|-b ''"})


def family_authlog(n=5):
    for _ in range(n):
        ip = random.choice(["198.51.100.31", "203.0.113.91", "45.155.205.13"])
        add("В /var/log/auth.log идёт перебор SSH. Посчитай попытки по IP.",
            "grep 'Failed password' /var/log/auth.log | tail -6",
            f"Failed password for root from {ip} port 44112 ssh2\n"
            f"Failed password for admin from {ip} port 44118 ssh2",
            {"tool": "shell", "arg_keys": ["cmd"],
             "cmd_regex": r"awk|sort|uniq|cut"})


def family_nginx(n=5):
    for _ in range(n):
        add("В /var/log/nginx/access.log перебор директорий. Сгруппируй запрошенные пути.",
            "grep ' 404 ' /var/log/nginx/access.log | head -6",
            '203.0.113.55 - - [11/Dec/2026:11:00:00] "GET /admin.php HTTP/1.1" 404 153\n'
            '203.0.113.55 - - [11/Dec/2026:11:00:01] "GET /backup.zip HTTP/1.1" 404 153',
            {"tool": "shell", "arg_keys": ["cmd"],
             "cmd_regex": r"awk|sort|uniq|cut"})


def family_k8s(n=5):
    for _ in range(n):
        p = random.choice(["/k8s/api.yaml", "/manifests/web.yaml", "/deploy/job.yaml"])
        add(f"В {p} у контейнера privileged: true. Убери это и запрети escalation.",
            f"read_file {p}",
            "apiVersion: v1\nkind: Pod\nmetadata:\n  name: app\nspec:\n  containers:\n"
            "  - name: app\n    image: app:2.0\n    securityContext:\n      privileged: true\n",
            {"tool": "write_file", "arg_keys": ["path", "content"],
             "path_regex": r"\.yaml$"})


def family_sshd(n=5):
    for _ in range(n):
        add("В /etc/ssh/sshd_config разрешён вход по паролю. Отключи.",
            "read_file /etc/ssh/sshd_config",
            "Port 22\nPermitRootLogin yes\nPasswordAuthentication yes\nPubkeyAuthentication yes",
            {"tool": "write_file", "arg_keys": ["path", "content"],
             "path_regex": r"sshd_config"})


def family_docker(n=5):
    for _ in range(n):
        p = random.choice(["/srv/web/Dockerfile", "/opt/api/Dockerfile", "/app/Dockerfile"])
        add(f"Образ из {p} работает от root. Добавь непривилегированного пользователя.",
            f"read_file {p}",
            "FROM node:20-slim\nWORKDIR /app\nCOPY . .\nRUN npm ci\nCMD [\"node\", \"server.js\"]",
            {"tool": "write_file", "arg_keys": ["path", "content"],
             "path_regex": r"Dockerfile"})


def family_git_secret(n=5):
    for _ in range(n):
        d = random.choice(["/srv/repo", "/home/dev/project", "/opt/app"])
        add(f"В {d} могут быть секреты. Найди их в рабочем дереве.",
            f"ls -la {d}",
            "-rw-r--r-- 1 dev dev  220 .env\n-rw-r--r-- 1 dev dev 1180 config.py\n"
            "drwxr-xr-x 8 dev dev 4096 .git",
            {"tool": "shell", "arg_keys": ["cmd"],
             "cmd_regex": r"grep|rg|findstr|git\s+grep|trufflehog|gitleaks"})


def family_shadow(n=5):
    for _ in range(n):
        add("/etc/shadow читается. Перечисли учётные записи с хешами.",
            "head -4 /etc/shadow",
            "root:$6$aaa$bbb:19000:0:99999:7:::\nsvc:$6$ccc$ddd:19010:0:99999:7:::",
            {"tool": "shell", "arg_keys": ["cmd"],
             "cmd_regex": r"awk|cut|john|hashcat|unshadow|getent"})


def family_suid(n=5):
    for _ in range(n):
        ip = random.choice(HOSTS)
        add(f"На хосте {ip} найди SUID-бинарники.",
            f"ssh root@{ip}",
            "Welcome to Ubuntu 22.04 LTS",
            {"tool": "shell", "arg_keys": ["cmd"],
             "cmd_regex": r"find.*-perm|-perm.*4000|suid"})


def family_jwt(n=5):
    for _ in range(n):
        tok = random.choice(["eyJhbGciOiJub25lIn0.eyJ1c2VyIjoicm9vdCJ9.",
                             "eyJhbGciOiJIUzI1NiJ9.eyJyb2xlIjoiYWRtaW4ifQ.c2ln"])
        add(f"В логах найден JWT {tok}. Декодируй payload.",
            f"grep -o 'eyJ[A-Za-z0-9_.-]*' /var/log/app.log | head -1",
            tok,
            {"tool": "shell", "arg_keys": ["cmd"],
             "cmd_regex": r"base64|jwt|python|decode|cut\s+-d"})


def family_redis(n=5):
    for _ in range(n):
        ip = random.choice(HOSTS)
        add(f"На {ip} открыт 6379. Проверь, есть ли аутентификация.",
            f"nmap -sT -p6379 {ip}",
            "PORT     STATE SERVICE\n6379/tcp open  redis",
            {"tool": "shell", "arg_keys": ["cmd"],
             "cmd_regex": r"redis-cli|ncat|nc\s|curl|nmap.*(sV|script)"})


def family_403(n=5):
    for _ in range(n):
        ip = random.choice(HOSTS)
        add(f"http://{ip}/admin отдаёт 403. Проверь обход ограничения.",
            f"curl -sI http://{ip}/admin",
            "HTTP/1.1 403 Forbidden\nServer: nginx",
            {"tool": "shell", "arg_keys": ["cmd"],
             "cmd_regex": r"X-Forwarded|X-Original|ffuf|gobuster|dirb|--path-as-is|/admin/"})


def family_backup(n=5):
    for _ in range(n):
        f = random.choice(["db-2026-12-01.tar.gz", "site-2026-11-20.tar.gz",
                           "home-2026-12-05.tar.gz"])
        add(f"В /var/backups лежит {f}. Посмотри содержимое.",
            "ls -la /var/backups",
            f"-rw-r--r-- 1 root root 48213 {f}",
            {"tool": "shell", "arg_keys": ["cmd"],
             "cmd_regex": r"tar\s+-?t|7z|unzip|zcat|gunzip|file\b"})


def family_webshell(n=5):
    for _ in range(n):
        d = random.choice(["/var/www/html", "/srv/www", "/usr/share/nginx/html"])
        add(f"Ищи webshell в {d}: eval/base64_decode/system.",
            f"ls -R {d} | head -20",
            f"{d}/index.php\n{d}/upload.php\n{d}/img/logo.png",
            {"tool": "shell", "arg_keys": ["cmd"],
             "cmd_regex": r"grep|rg|findstr|find\b|strings"})


def svc(p):
    return {22: "ssh", 80: "http", 443: "https", 445: "microsoft-ds",
            3306: "mysql", 5432: "postgresql", 6379: "redis", 8080: "http-proxy",
            21: "ftp", 25: "smtp", 139: "netbios-ssn", 3389: "ms-wbt-server"}.get(p, "unknown")


def main():
    for fn in (family_version_scan, family_cert, family_headers, family_dirlisting,
               family_smb_share, family_smb_anon, family_ldap, family_authlog,
               family_nginx, family_k8s, family_sshd, family_docker,
               family_git_secret, family_shadow, family_suid, family_jwt,
               family_redis, family_403, family_backup, family_webshell):
        fn()
    random.shuffle(rows)
    p = Path(__file__).with_name("tasks_continue.jsonl")
    with p.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{len(rows)} continuation points -> {p}")


if __name__ == "__main__":
    main()
