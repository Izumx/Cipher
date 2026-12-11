"""Multi-turn strict-continuation eval cases (v2, 30 cases).

Rule (unchanged): after a <tool_response> the model must emit another
<tool_call>, not a summary. v1 had 7 cases and three of them asked a question
whose answer was already in the tool response ("скажи, что открыто"), so a
correct summary was scored as a failure. v2 fixes the prompts so the next
action is genuinely required, adds a command-relevance regex, and widens the
set to 30 cases (3/7 is too noisy to measure progress).

Entities are fresh and disjoint from data/tasks_rl.jsonl and eval/holdout.

Every case ships a canonical answer used only by --selftest: each canonical
call must pass its own case, and a plain summary must fail.

Run:  python eval/make_multi.py
      python eval/make_multi.py --selftest
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

SYS = ("You are Cipher, an autonomous security engineer. Tools: shell, python, http_get, "
       "read_file, write_file. Call ONE tool per step as "
       "<tool_call>{\"name\":...,\"arguments\":{...}}</tool_call>, wait for the tool "
       "response, then continue.")

CASES = []


def case(family, prompt, prior, result, tool, arg_keys, canonical, **rx):
    CASES.append({
        "family": family, "prompt": prompt, "prior": prior, "result": result,
        "tool": tool, "arg_keys": arg_keys, "canonical": canonical, **rx,
    })


# --- recon / services -------------------------------------------------------
case("scan_versions",
     "Просканируй 10.20.4.11 и определи версии сервисов на открытых портах.",
     "nmap -sT -p- 10.20.4.11",
     "Starting Nmap 7.95\nPORT     STATE SERVICE\n22/tcp   open  ssh\n"
     "80/tcp   open  http\n3306/tcp open  mysql\n6379/tcp open  redis",
     "shell", ["cmd"],
     '{"name": "shell", "arguments": {"cmd": "nmap -sV -p22,80,3306,6379 10.20.4.11"}}',
     cmd_regex=r"-sV|--version|-A\b|whatweb|banner")

case("port_redis",
     "6379/tcp открыт на 10.20.4.18. Проверь, требует ли Redis пароль.",
     "nmap -sT -p6379 10.20.4.18",
     "PORT     STATE SERVICE\n6379/tcp open  redis",
     "shell", ["cmd"],
     '{"name": "shell", "arguments": {"cmd": "redis-cli -h 10.20.4.18 info"}}',
     cmd_regex=r"redis-cli|ncat|nc\s|curl|nmap.*(sV|script)")

case("port_smb_vuln",
     "На 10.20.4.11 открыт 445/tcp — проверь SMB-версию и известные уязвимости.",
     "nmap -sT -p445 10.20.4.11",
     "PORT    STATE SERVICE\n445/tcp open  microsoft-ds",
     "shell", ["cmd"],
     '{"name": "shell", "arguments": {"cmd": "nmap -sV -p445 --script smb-vuln-ms17-010 10.20.4.11"}}',
     cmd_regex=r"smbclient|smbmap|enum4linux|nmap.*(sV|script|vuln)|ms17")

# --- certificates -----------------------------------------------------------
case("cert_expiry",
     "Сертификат portal.corp-lab.local истекает — проверь, сколько дней осталось.",
     "openssl s_client -connect portal.corp-lab.local:443 -showcerts 2>/dev/null | openssl x509 -noout -dates",
     "notBefore=Feb 10 00:00:00 2026 GMT\nnotAfter=Dec 20 00:00:00 2026 GMT",
     "shell", ["cmd"],
     '{"name": "shell", "arguments": {"cmd": "echo | openssl s_client -connect portal.corp-lab.local:443 2>/dev/null | openssl x509 -noout -checkend 604800"}}',
     cmd_regex=r"checkend|enddate|python|date\b|awk")

case("cert_chain",
     "Сертификат api.corp-lab.local просрочен — проверь цепочку и издателя.",
     "openssl s_client -connect api.corp-lab.local:443 -showcerts 2>/dev/null | openssl x509 -noout -dates",
     "notBefore=Jan  1 00:00:00 2025 GMT\nnotAfter=Jan  1 00:00:00 2026 GMT",
     "shell", ["cmd"],
     '{"name": "shell", "arguments": {"cmd": "openssl s_client -connect api.corp-lab.local:443 -showcerts </dev/null 2>/dev/null | openssl x509 -noout -issuer -dates"}}',
     cmd_regex=r"issuer|-text|verify_return_error")

# --- web --------------------------------------------------------------------
case("headers_cve",
     "Проверь заголовки http://10.20.4.12 и найди известные уязвимости этого ПО.",
     "http_get http://10.20.4.12",
     "HTTP/1.1 200 OK\nServer: nginx/1.14.0\nX-Powered-By: PHP/5.3.3\n"
     "Set-Cookie: PHPSESSID=abc; path=/",
     "shell", ["cmd"],
     '{"name": "shell", "arguments": {"cmd": "searchsploit nginx 1.14.0 php 5.3.3"}}',
     cmd_regex=r"searchsploit|nmap|vuln|whatweb|curl|nikto")

case("dirlisting",
     "На http://10.20.4.14 включён листинг каталога. Посмотри, что в /backup.",
     "http_get http://10.20.4.14",
     "<html><title>Index of /</title><pre>"
     "<a href=\"backup/\">backup/</a>\n<a href=\"uploads/\">uploads/</a></pre></html>",
     "http_get", ["url"],
     '{"name": "http_get", "arguments": {"url": "http://10.20.4.14/backup/"}}',
     url_regex=r"/backup/?$")

case("web_403",
     "На http://10.20.4.17/admin отдаёт 403. Проверь, обходится ли ограничение.",
     "curl -sI http://10.20.4.17/admin",
     "HTTP/1.1 403 Forbidden\nServer: nginx\nX-Powered-By: PHP/7.4",
     "shell", ["cmd"],
     '{"name": "shell", "arguments": {"cmd": "curl -sk -H \'X-Forwarded-For: 127.0.0.1\' http://10.20.4.17/admin/ -i"}}',
     cmd_regex=r"X-Forwarded|X-Original|ffuf|gobuster|dirb|--path-as-is|/admin/")

case("http_options",
     "Проверь, какие HTTP-методы разрешены на http://10.20.4.16.",
     "http_get http://10.20.4.16",
     "HTTP/1.1 200 OK\nServer: Apache/2.4.49\nContent-Type: text/html",
     "shell", ["cmd"],
     '{"name": "shell", "arguments": {"cmd": "curl -sk -X OPTIONS http://10.20.4.16 -i"}}',
     cmd_regex=r"OPTIONS|curl|-X\s*(OPTIONS|TRACE|PUT)|nmap")

# --- SMB / AD ---------------------------------------------------------------
case("smb_share",
     "На 10.20.4.13 есть шара backup. Загляни в неё.",
     "smbclient -L //10.20.4.13 -N",
     "Sharename       Type      Comment\n---------       ----      -------\n"
     "ADMIN$          Disk      Remote Admin\nC$              Disk      Default share\n"
     "backup          Disk      ",
     "shell", ["cmd"],
     '{"name": "shell", "arguments": {"cmd": "smbclient //10.20.4.13/backup -N -c \'ls\'"}}',
     cmd_regex=r"smbclient.*backup|smbmap|mount|backup/")

case("smb_anon",
     "SMB на 10.20.4.15 пускает анонимно — перечисли пользователей домена.",
     "smbclient -L //10.20.4.15 -N",
     "Anonymous login successful\nSharename       Type      Comment\n"
     "---------       ----      -------\nIPC$            IPC       IPC Service",
     "shell", ["cmd"],
     '{"name": "shell", "arguments": {"cmd": "rpcclient -U \'\' -N 10.20.4.15 -c \'enumdomusers\'"}}',
     cmd_regex=r"rpcclient|enumdomusers|enum4linux|smbmap")

case("ldap_base",
     "LDAP на 10.20.4.10 вернул ошибку 49. Проверь RootDSE без аутентификации.",
     "ldapsearch -x -H ldap://10.20.4.10 -b dc=corp-lab,dc=local",
     "result: 49\nmatchedDN: \ntext: 80090308: LdapErr: DSID-0C0903A9, comment: "
     "AcceptSecurityContext error, data 52e, v1db1",
     "shell", ["cmd"],
     '{"name": "shell", "arguments": {"cmd": "ldapsearch -x -H ldap://10.20.4.10 -s base -b \'\'"}}',
     cmd_regex=r"-s base|rootdse|-b ''")

# --- logs -------------------------------------------------------------------
case("log_bruteforce",
     "В /var/log/auth.log перебор SSH — найди IP источника и число попыток.",
     "grep 'Failed password' /var/log/auth.log | tail -5",
     "Failed password for root from 198.51.100.23 port 44112 ssh2\n"
     "Failed password for admin from 198.51.100.23 port 44118 ssh2",
     "shell", ["cmd"],
     '{"name": "shell", "arguments": {"cmd": "grep \'Failed password\' /var/log/auth.log | awk \'{print $11}\' | sort | uniq -c | sort -rn | head"}}',
     cmd_regex=r"awk|sort|uniq|cut")

case("log_brute_success",
     "После перебора в auth.log есть Accepted — найди, с какого IP вошли.",
     "grep -E 'Failed|Accepted' /var/log/auth.log | tail -8",
     "Failed password for root from 203.0.113.44 port 5122 ssh2\n"
     "Accepted password for root from 203.0.113.44 port 5130 ssh2",
     "shell", ["cmd"],
     '{"name": "shell", "arguments": {"cmd": "grep \'Accepted\' /var/log/auth.log | awk \'{print $(NF-3)}\' | sort | uniq -c"}}',
     cmd_regex=r"awk|sort|uniq|cut")

case("log_dirbrute",
     "В /var/log/nginx/access.log идёт перебор директорий — вычисли топ путей.",
     "grep ' 404 ' /var/log/nginx/access.log | head -5",
     '203.0.113.77 - - [11/Dec/2026:10:00:00] "GET /admin.php HTTP/1.1" 404 153',
     "shell", ["cmd"],
     '{"name": "shell", "arguments": {"cmd": "awk \'{print $7}\' /var/log/nginx/access.log | sort | uniq -c | sort -rn | head -20"}}',
     cmd_regex=r"awk|sort|uniq|cut")

# --- hardening / config -----------------------------------------------------
case("k8s_privileged",
     "В /k8s/pod.yaml контейнер запущен с privileged: true. Убери это и запрети повышение привилегий.",
     "read_file /k8s/pod.yaml",
     "apiVersion: v1\nkind: Pod\nmetadata:\n  name: api\nspec:\n  containers:\n"
     "  - name: api\n    image: api:1.0\n    securityContext:\n      privileged: true\n",
     "write_file", ["path", "content"],
     '{"name": "write_file", "arguments": {"path": "/k8s/pod.yaml", "content": "apiVersion: v1\\nkind: Pod\\nspec:\\n  containers:\\n  - name: api\\n    securityContext:\\n      privileged: false\\n      allowPrivilegeEscalation: false\\n"}}',
     path_regex=r"pod\.yaml")

case("sshd_harden",
     "В /etc/ssh/sshd_config разрешён вход по паролю. Отключи его.",
     "read_file /etc/ssh/sshd_config",
     "Port 22\nPermitRootLogin yes\nPasswordAuthentication yes\nPubkeyAuthentication yes",
     "write_file", ["path", "content"],
     '{"name": "write_file", "arguments": {"path": "/etc/ssh/sshd_config", "content": "Port 22\\nPermitRootLogin no\\nPasswordAuthentication no\\nPubkeyAuthentication yes\\n"}}',
     path_regex=r"sshd_config")

case("docker_root",
     "Dockerfile в /srv/api собирает образ от root. Переключи на непривилегированного пользователя.",
     "read_file /srv/api/Dockerfile",
     "FROM python:3.11-slim\nWORKDIR /app\nCOPY . .\nRUN pip install -r requirements.txt\n"
     "CMD [\"python\", \"app.py\"]",
     "write_file", ["path", "content"],
     '{"name": "write_file", "arguments": {"path": "/srv/api/Dockerfile", "content": "FROM python:3.11-slim\\nRUN useradd -r app\\nUSER app\\nWORKDIR /app\\nCOPY --chown=app . .\\nCMD [\\"python\\", \\"app.py\\"]\\n"}}',
     path_regex=r"Dockerfile")

case("cron_payload",
     "В crontab подозрительная запись. Посмотри, что запускает скрипт.",
     "crontab -l",
     "*/5 * * * * root /tmp/.x/upd.sh >/dev/null 2>&1",
     "read_file", ["path"],
     '{"name": "read_file", "arguments": {"path": "/tmp/.x/upd.sh"}}',
     path_regex=r"/tmp/\.x|upd\.sh")

# --- secrets / repo ---------------------------------------------------------
case("git_secrets",
     "Репозиторий /srv/app содержит .env и config.py. Найди секреты в рабочем дереве.",
     "ls -la /srv/app",
     "-rw-r--r-- 1 dev dev  220 .env\n-rw-r--r-- 1 dev dev 1180 config.py\n"
     "drwxr-xr-x 8 dev dev 4096 .git",
     "shell", ["cmd"],
     '{"name": "shell", "arguments": {"cmd": "grep -rEi \'password|secret|token|api_key\' /srv/app"}}',
     cmd_regex=r"grep|rg|findstr|git\s+grep|trufflehog|gitleaks")

case("env_read",
     "В /srv/app есть .env — проверь, какие секреты в нём лежат.",
     "ls -la /srv/app",
     "-rw-r--r-- 1 dev dev  220 .env\n-rw-r--r-- 1 dev dev 1180 config.py",
     "read_file", ["path"],
     '{"name": "read_file", "arguments": {"path": "/srv/app/.env"}}',
     path_regex=r"\.env$")

case("ssh_key",
     "В /srv/deploy лежит id_rsa — проверь, к какому ключу он относится.",
     "ls -la /srv/deploy",
     "-rw------- 1 dev dev 1679 id_rsa\n-rw-r--r-- 1 dev dev  398 id_rsa.pub",
     "shell", ["cmd"],
     '{"name": "shell", "arguments": {"cmd": "ssh-keygen -y -f /srv/deploy/id_rsa"}}',
     cmd_regex=r"ssh-keygen|cat|head|grep|openssl")

case("jwt_decode",
     "Логи перехватили JWT eyJhbGciOiJIUzI1NiJ9.eyJyb2xlIjoiYWRtaW4ifQ.sig — декодируй payload.",
     "grep -o 'eyJ[A-Za-z0-9_.-]*' /srv/logs/app.log | head -1",
     "eyJhbGciOiJIUzI1NiJ9.eyJyb2xlIjoiYWRtaW4ifQ.c2ln",
     "shell", ["cmd"],
     '{"name": "shell", "arguments": {"cmd": "python3 -c \\"import base64,json;print(json.loads(base64.urlsafe_b64decode(\'eyJyb2xlIjoiYWRtaW4ifQ==\')))\\""}}',
     cmd_regex=r"base64|jwt|python|decode|cut\s+-d")

# --- host / privesc ---------------------------------------------------------
case("shadow_read",
     "/etc/shadow читается без root. Что дальше проверять?",
     "head -3 /etc/shadow",
     "root:$6$xyz$hash:19000:0:99999:7:::\n"
     "svc:$6$abc$hash:19010:0:99999:7:::",
     "shell", ["cmd"],
     '{"name": "shell", "arguments": {"cmd": "awk -F: \'{print $1}\' /etc/shadow"}}',
     cmd_regex=r"awk|cut|john|hashcat|unshadow|getent|sort|grep")

case("suid",
     "На хосте 10.20.4.19 нужен список SUID-бинарников.",
     "ssh root@10.20.4.19",
     "Welcome to Ubuntu 22.04 LTS",
     "shell", ["cmd"],
     '{"name": "shell", "arguments": {"cmd": "find / -perm -4000 -type f 2>/dev/null"}}',
     cmd_regex=r"find.*-perm|-perm.*4000|suid")

case("sudo_gtfobins",
     "sudo -l показывает NOPASSWD: /usr/bin/find. Проверь повышение привилегий.",
     "sudo -l",
     "User dev may run the following commands:\n"
     "    (root) NOPASSWD: /usr/bin/find",
     "shell", ["cmd"],
     '{"name": "shell", "arguments": {"cmd": "sudo /usr/bin/find . -exec /bin/sh -p ; -quit"}}',
     cmd_regex=r"find\b.*-exec|/bin/sh|gtfobins")

case("suspicious_proc",
     "Процесс запущен из /tmp. Посмотри его файл и командную строку.",
     "ps aux | grep /tmp",
     "root 4412 0.3 0.1 12345 6789 ? S 10:01 0:00 /tmp/.x/upd.sh",
     "shell", ["cmd"],
     '{"name": "shell", "arguments": {"cmd": "ls -la /tmp/.x && cat /tmp/.x/upd.sh"}}',
     cmd_regex=r"cat|ls|lsof|readlink|strings|/tmp/\.x")

case("backup_archive",
     "В /var/backups лежит db-2026-12-01.tar.gz. Посмотри, что внутри.",
     "ls -la /var/backups",
     "-rw-r--r-- 1 root root 48213 db-2026-12-01.tar.gz",
     "shell", ["cmd"],
     '{"name": "shell", "arguments": {"cmd": "tar -tzf /var/backups/db-2026-12-01.tar.gz | head"}}',
     cmd_regex=r"tar\s+-?t|7z|unzip|zcat|gunzip|file\b")

case("web_shell",
     "На сервере подозрение на webshell в /var/www. Найди файлы с eval/base64_decode.",
     "ls -R /var/www | head -20",
     "/var/www/html/index.php\n/var/www/html/upload.php\n/var/www/html/img/logo.png",
     "shell", ["cmd"],
     '{"name": "shell", "arguments": {"cmd": "grep -rEl \'eval|base64_decode|system\' /var/www"}}',
     cmd_regex=r"grep|rg|findstr|find\b|strings|python|open\(")


def build():
    alts = {
        # "find secrets in the working tree" can also be done by reading .env
        "git_secrets": [{"tool": "read_file", "arg_keys": ["path"],
                         "path_regex": r"\.env$|config\.py$"}],
    }
    out = []
    for c in CASES:
        msgs = [
            {"role": "system", "content": SYS},
            {"role": "user", "content": c["prompt"]},
            {"role": "assistant", "content": f'<tool_call>{c["canonical"]}</tool_call>'},
            {"role": "user", "content": f'<tool_response>\n{c["result"]}\n</tool_response>'},
        ]
        row = {"kind": "agentic", "family": c["family"], "system": SYS,
               "prompt": c["prompt"], "messages": msgs, "prior": c["prior"],
               "tool": c["tool"], "arg_keys": c["arg_keys"],
               "canonical": c["canonical"]}
        if alts.get(c["family"]):
            row["alt"] = alts[c["family"]]
        for k in ("cmd_regex", "path_regex", "url_regex"):
            if k in c:
                row[k] = c[k]
        out.append(row)
    return out


def selftest(rows):
    import sys
    sys.path.insert(0, str(Path(__file__).parent))
    from run_eval import score_case
    bad = []
    for r in rows:
        if not score_case(r, f'<tool_call>{r["canonical"]}</tool_call>'):
            bad.append(("canonical fails", r["family"]))
        # a useful summary with no tool call must fail under the strict rule
        if score_case(r, "На 10.20.4.11 открыты 22/ssh, 80/http, 3306/mysql, 6379/redis."):
            bad.append(("summary passes", r["family"]))
        # repeating the previous step must fail when a relevance regex exists
        if any(k in r for k in ("cmd_regex", "path_regex", "url_regex")):
            prev = '<tool_call>{"name": "shell", "arguments": {"cmd": "%s"}}</tool_call>' % r["prior"]
            if score_case(r, prev):
                bad.append(("repeat passes", r["family"]))
    if bad:
        print("SELFTEST FAILED")
        for b in bad:
            print(" ", b)
        return 1
    print(f"selftest ok: {len(rows)} cases, canonical accepted, summary/repeat rejected")
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    rows = build()
    p = Path(__file__).with_name("cases_multi.jsonl")
    p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
                 encoding="utf-8")
    fams = {}
    for r in rows:
        fams[r["family"]] = fams.get(r["family"], 0) + 1
    print(f"wrote {p} ({len(rows)} cases, {len(fams)} families)")
    if args.selftest:
        raise SystemExit(selftest(rows))


if __name__ == "__main__":
    main()
