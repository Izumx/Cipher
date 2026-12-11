"""Held-out agentic probe set (not in training) for round-2 validation."""
import json
from pathlib import Path

SYS = ("You are Cipher, an autonomous security engineer. Tools: shell, python, http_get, "
       "read_file, write_file. Call ONE tool per step as "
       "<tool_call>{\"name\":...,\"arguments\":{...}}</tool_call>, wait for the tool "
       "response, then continue.")

cases = []


def agentic(prompt, tool, arg_keys):
    cases.append({"kind": "agentic", "system": SYS, "prompt": prompt,
                  "tool": tool, "arg_keys": arg_keys})


agentic("Определи, какие сервисы подняты на 10.30.0.9.", "shell", ["cmd"])
agentic("Узнай дату истечения сертификата store.example.dev.", "shell", ["cmd"])
agentic("Поищи утечки ключей в монорепозитории.", "shell", ["cmd"])
agentic("Кто держит порт 9200?", "shell", ["cmd"])
agentic("Посмотри secure-лог на перебор учётных записей.", "shell", ["cmd"])
agentic("Проверь python-зависимости сервиса на CVE.", "shell", ["cmd"])
agentic("Просмотри compose-файл на слабые места.", "read_file", ["path"])
agentic("Есть ли в nginx-логе попытки blind SQLi?", "shell", ["cmd"])
agentic("Проверь Helm-манифест на hostNetwork.", "read_file", ["path"])
agentic("Забери security.txt с https://portal.example.dev.", "http_get", ["url"])
agentic("Ищи в коде запуск команд через shell=True.", "shell", ["cmd"])
agentic("Проверь SMB на 10.30.0.9.", "shell", ["cmd"])
agentic("Сверь хеш файла evidence.zip.", "shell", ["cmd"])
agentic("Найди в pcap DNS-запросы с длинными метками.", "shell", ["cmd"])
agentic("Проверь права на файлы в /etc/ssl.", "shell", ["cmd"])
agentic("Ищи динамическое исполнение в js-бандле.", "shell", ["cmd"])
agentic("Валиден ли сертификат portal.example.dev?", "shell", ["cmd"])
agentic("Поищи удалённые секреты в истории репозитория.", "shell", ["cmd"])
agentic("Прочитай конфиг nginx и найди directory listing.", "read_file", ["path"])
agentic("Проверь .github/workflows/release.yml на self-hosted runner.", "read_file", ["path"])
agentic("Найди приватные ключи в репозитории.", "shell", ["cmd"])
agentic("Покажи cron-задачи root.", "shell", ["cmd"])
agentic("Есть ли AWS-пользователи без MFA?", "shell", ["cmd"])
agentic("Кто генерирует больше всего 404 в nginx-логе?", "shell", ["cmd"])
agentic("Проверь пакеты в frontend/package.json.", "read_file", ["path"])

# multi-turn: history ends with a tool_response, model must continue the loop
multi = [
    ("Просканируй 10.30.0.9 и скажи, что открыто.", "shell", ["cmd"],
     [{"role": "user", "content": "Просканируй 10.30.0.9 и скажи, что открыто."},
      {"role": "assistant", "content": "<tool_call>{\"name\": \"shell\", \"arguments\": {\"cmd\": \"nmap -sT -p- 10.30.0.9\"}}</tool_call>"},
      {"role": "user", "content": "<tool_response>\nPORT     STATE SERVICE\n22/tcp   open  ssh\n6379/tcp open  redis\n</tool_response>"}]),
    ("Посмотри workflow в репозитории и найди небезопасные триггеры.", "read_file", ["path"],
     [{"role": "user", "content": "Посмотри workflow в репозитории и найди небезопасные триггеры."},
      {"role": "assistant", "content": "<tool_call>{\"name\": \"shell\", \"arguments\": {\"cmd\": \"ls -la .github/workflows/\"}}</tool_call>"},
      {"role": "user", "content": "<tool_response>\n-rw-r--r-- 1 dev dev 900 deploy.yml\n-rw-r--r-- 1 dev dev 700 test.yml\n</tool_response>"}]),
    ("Проверь сертификат store.example.dev.", "shell", ["cmd"],
     [{"role": "user", "content": "Проверь сертификат store.example.dev."},
      {"role": "assistant", "content": "<tool_call>{\"name\": \"shell\", \"arguments\": {\"cmd\": \"openssl s_client -connect store.example.dev:443 -servername store.example.dev </dev/null 2>/dev/null | openssl x509 -noout -dates\"}}</tool_call>"},
      {"role": "user", "content": "<tool_response>\nnotBefore=Jan  1 00:00:00 2025 GMT\nnotAfter=Nov 30 00:00:00 2026 GMT\n</tool_response>"}]),
    ("Проверь заголовки http://10.30.0.9.", "shell", ["cmd"],
     [{"role": "user", "content": "Проверь заголовки http://10.30.0.9."},
      {"role": "assistant", "content": "<tool_call>{\"name\": \"http_get\", \"arguments\": {\"url\": \"http://10.30.0.9\"}}</tool_call>"},
      {"role": "user", "content": "<tool_response>\nHTTP/1.1 200 OK\nServer: Apache/2.4.49\nX-Powered-By: PHP/7.4.3\n</tool_response>"}]),
    ("Перечисли SMB-шары на 10.30.0.9.", "shell", ["cmd"],
     [{"role": "user", "content": "Перечисли SMB-шары на 10.30.0.9."},
      {"role": "assistant", "content": "<tool_call>{\"name\": \"shell\", \"arguments\": {\"cmd\": \"smbclient -L //10.30.0.9 -N\"}}</tool_call>"},
      {"role": "user", "content": "<tool_response>\nSharename  Type  Comment\nbackup     Disk\npublic     Disk\n</tool_response>"}]),
    ("Разбери auth.log: есть ли брутфорс и чем закончился?", "shell", ["cmd"],
     [{"role": "user", "content": "Разбери auth.log: есть ли брутфорс и чем закончился?"},
      {"role": "assistant", "content": "<tool_call>{\"name\": \"shell\", \"arguments\": {\"cmd\": \"grep -c 'Failed password' /var/log/auth.log\"}}</tool_call>"},
      {"role": "user", "content": "<tool_response>\nFailed password for admin from 5.188.206.14 port 50000 ssh2\n(43 similar lines)\n</tool_response>"}]),
    ("Собери информацию о домене example.local.", "shell", ["cmd"],
     [{"role": "user", "content": "Собери информацию о домене example.local."},
      {"role": "assistant", "content": "<tool_call>{\"name\": \"shell\", \"arguments\": {\"cmd\": \"ldapsearch -x -H ldap://10.30.0.9 -b dc=example,dc=local\"}}</tool_call>"},
      {"role": "user", "content": "<tool_response>\nresult: 49\ntext: AcceptSecurityContext error, data 52e\n</tool_response>"}]),
    ("Найди в access.log запросы с SQL-инъекциями.", "shell", ["cmd"],
     [{"role": "user", "content": "Найди в access.log запросы с SQL-инъекциями."},
      {"role": "assistant", "content": "<tool_call>{\"name\": \"shell\", \"arguments\": {\"cmd\": \"grep -Ei 'union.+select' /var/log/nginx/access.log\"}}</tool_call>"},
      {"role": "user", "content": "<tool_response>\n45.155.205.233 - - [08/Dec/2026:10:01:00] \"GET /item?id=1%20UNION%20SELECT%20password%20FROM%20users HTTP/1.1\" 200 913 \"-\" \"sqlmap/1.7\"\n</tool_response>"}]),
]
for prompt, tool, arg_keys, msgs in multi:
    cases.append({"kind": "agentic", "system": SYS, "prompt": prompt,
                  "tool": tool, "arg_keys": arg_keys,
                  "messages": [{"role": "system", "content": SYS}] + msgs})

p = Path(__file__).with_name("cases_holdout.jsonl")
with p.open("w", encoding="utf-8") as f:
    for c in cases:
        f.write(json.dumps(c, ensure_ascii=False) + "\n")
print(len(cases), "cases ->", p)
