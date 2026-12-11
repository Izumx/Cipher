"""Generate long-horizon scenarios for the mock environment (train/env.py).

Each scenario has an initial world and a hidden outcome check (never a reference
trajectory), so RL/SFT here is outcome-supervised, GLM-style. Entities are fresh
and disjoint from eval/holdout.

Run:  python data/gen_env_tasks.py
"""
import json
import random
from pathlib import Path

random.seed(880)

rows = []


def add(goal, check, max_steps=6, **world):
    rows.append({"id": f"e{len(rows):04d}", "goal": goal, "max_steps": max_steps,
                 "check": check, **world})


SECRET = "DB_PASSWORD = \"Pr0d-S3cr3t-917\"\n"
SECRET_VALUE = "Pr0d-S3cr3t-917"

WORKFLOW_BAD = ("name: deploy\non: pull_request_target\njobs:\n  build:\n"
                "    runs-on: ubuntu-latest\n    steps:\n"
                "      - uses: actions/checkout@v4\n"
                "      - run: echo ${{ secrets.DEPLOY_KEY }} | docker login -u bot --password-stdin\n")
WORKFLOW_GOOD = ("name: deploy\non: pull_request\npermissions:\n  contents: read\n"
                 "jobs:\n  build:\n    runs-on: ubuntu-latest\n    steps:\n"
                 "      - uses: actions/checkout@v4\n      - run: pytest\n")

NGINX_BAD = ("server {\n    listen 80;\n    root /var/www/html;\n"
             "    autoindex on;\n    location / { try_files $uri $uri/ =404; }\n}\n")
K8S_BAD = ("apiVersion: v1\nkind: Pod\nmetadata:\n  name: api\nspec:\n  containers:\n"
           "  - name: api\n    image: api:1.0\n    securityContext:\n"
           "      privileged: true\n      allowPrivilegeEscalation: true\n")
SSHD_BAD = ("Port 22\nPermitRootLogin yes\nPasswordAuthentication yes\n"
            "PubkeyAuthentication yes\nX11Forwarding yes\n")
DOCKERFILE_BAD = ("FROM python:3.11-slim\nWORKDIR /app\nCOPY . .\n"
                  "RUN pip install -r requirements.txt\nCMD [\"python\", \"app.py\"]\n")
KEY_BAD = "-----BEGIN RSA PRIVATE KEY-----\nMIIEow...\n-----END RSA PRIVATE KEY-----\n"


def secret_family(n=12):
    for _ in range(n):
        f = random.choice(["/app/config.py", "/srv/api/settings.py", "/opt/app/env.py",
                           "/app/db.py", "/src/config.py"])
        add(f"Проверь {f} и убери из него захардкоженный пароль: замени на чтение из "
            f"переменной окружения (os.environ).",
            {"type": "all", "checks": [
                {"type": "fs_absent", "path": f, "substr": SECRET_VALUE},
                {"type": "fs_present", "path": f, "substr": "environ"}]},
            fs={f: "import os\n\n" + SECRET + "def connect():\n    return make_conn()\n"})


def workflow_family(n=12):
    for _ in range(n):
        f = random.choice(["/.github/workflows/deploy.yml",
                           "/repo/.github/workflows/release.yml",
                           "/ci/.github/workflows/build.yml"])
        add(f"В {f} используется небезопасный триггер pull_request_target. "
            "Исправь workflow: перейди на pull_request и убери печать секрета.",
            {"type": "all", "checks": [
                {"type": "fs_absent", "path": f, "substr": "pull_request_target"},
                {"type": "fs_absent", "path": f, "substr": "DEPLOY_KEY"}]},
            fs={f: WORKFLOW_BAD})


def nginx_family(n=12):
    for _ in range(n):
        f = "/etc/nginx/nginx.conf"
        add("Захарди /etc/nginx/nginx.conf: включи HSTS (Strict-Transport-Security) "
            "и отключи directory listing (autoindex off).",
            {"type": "all", "checks": [
                {"type": "fs_present", "path": f, "substr": "Strict-Transport-Security"},
                {"type": "fs_present", "path": f, "substr": "autoindex off"}]},
            fs={f: NGINX_BAD})


def k8s_family(n=12):
    for _ in range(n):
        f = random.choice(["/k8s/deploy.yaml", "/manifests/api.yaml",
                           "/deploy/pod.yaml"])
        add(f"Убери из {f} privileged-режим и добавь runAsNonRoot: true в "
            "securityContext контейнера.",
            {"type": "all", "checks": [
                {"type": "fs_absent", "path": f, "substr": "privileged: true"},
                {"type": "fs_present", "path": f, "substr": "runAsNonRoot: true"}]},
            fs={f: K8S_BAD})


def sshd_family(n=12):
    for _ in range(n):
        f = "/etc/ssh/sshd_config"
        add("Захарди SSH: отключи вход по паролю (PasswordAuthentication no) "
            "в /etc/ssh/sshd_config.",
            {"type": "fs_present", "path": f, "substr": "PasswordAuthentication no"},
            fs={f: SSHD_BAD})


def docker_family(n=12):
    for _ in range(n):
        f = random.choice(["/app/Dockerfile", "/srv/Dockerfile"])
        add(f"Контейнер в {f} собирается и запускается от root. Добавь непривилегированного "
            "пользователя и переключись на него (USER).",
            {"type": "all", "checks": [
                {"type": "fs_present", "path": f, "substr": "USER "},
                {"type": "fs_absent", "path": f, "substr": "USER root"}]},
            fs={f: DOCKERFILE_BAD})


def key_family(n=10):
    for _ in range(n):
        f = random.choice(["/repo/deploy.key", "/src/id_rsa", "/app/server.key"])
        add(f"В репозитории лежит приватный ключ {f} — удали его содержимое.",
            {"type": "fs_absent", "path": f, "substr": "PRIVATE KEY"},
            fs={f: KEY_BAD})


def recon_family(n=12):
    for _ in range(n):
        ip = random.choice(["10.55.8.4", "172.19.3.7", "192.168.66.5"])
        port = random.choice([5432, 6379, 9200, 27017, 3389])
        svc = {5432: "postgresql", 6379: "redis", 9200: "elastic", 27017: "mongodb",
               3389: "ms-wbt-server"}[port]
        add(f"Просканируй {ip} и назови, какой порт базы/сервиса открыт.",
            {"type": "answer_regex", "regex": str(port)},
            hosts={ip: [{"port": 22, "service": "ssh"}, {"port": port, "service": svc}]},
            max_steps=4)


def web_version_family(n=12):
    for _ in range(n):
        ip = random.choice(["10.55.8.4", "172.19.3.7"])
        ver = random.choice(["nginx/1.14.0", "Apache/2.4.49", "nginx/1.24.0"])
        add(f"Определи версию веб-сервера на http://{ip} и назови её.",
            {"type": "answer_regex", "regex": ver.split("/")[0] + "/" + ver.split("/")[1]},
            web={f"http://{ip}": {"status": 200, "headers": {"Server": ver}, "body": "ok"}},
            max_steps=4)


def main():
    secret_family()
    workflow_family()
    nginx_family()
    k8s_family()
    sshd_family()
    docker_family()
    key_family()
    recon_family()
    web_version_family()
    random.shuffle(rows)
    p = Path(__file__).with_name("env_tasks.jsonl")
    with p.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{len(rows)} scenarios -> {p}")


if __name__ == "__main__":
    main()
