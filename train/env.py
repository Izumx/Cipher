"""Stateful mock environment for long-horizon agent RL (GLM-style).

Instead of feeding canned tool responses, the scenario defines an initial world
(filesystem, logs, hosts/ports, web endpoints, certs, SMB shares, cron, ldap) and
a hidden check on the *result*. The agent acts with read_file / write_file /
http_get / shell; the environment answers deterministically from its state and
mutates it on write_file. Reward comes from the hidden checker — the verifier
never sees a reference trajectory, only whether the outcome is correct.

This is the local analogue of Zhipu's "realistic long-horizon environments".

Scenario schema (JSON):
    {
      "id": str, "goal": str, "max_steps": int,
      "fs":   {path: content},
      "logs": {path: text},
      "hosts": {ip: [{"port": int, "service": str}]},
      "web":  {url: {"status": int, "headers": {..}, "body": str}},
      "certs":{host: {"notBefore": str, "notAfter": str, "days_left": int}},
      "smb":  {ip: [{"share": str, "access": str}]},
      "cron": [str], "ldap": {host: {"error": str, "info": str}},
      "check": {...}
    }
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field

AGENT_SYS = ("You are Cipher, an autonomous security engineer. Tools: shell, python, "
             "http_get, read_file, write_file. Call ONE tool per step as "
             "<tool_call>{\"name\":...,\"arguments\":{...}}</tool_call>, wait for the "
             "tool response, then continue. When the task is done, reply with a "
             "short summary and no tool call.")

TOOLCALL = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)


@dataclass
class Env:
    scenario: dict
    fs: dict = field(default_factory=dict)
    trace: list = field(default_factory=list)
    done: bool = False

    def __post_init__(self):
        self.fs = dict(self.scenario.get("fs", {}))
        self.logs = dict(self.scenario.get("logs", {}))
        self.hosts = self.scenario.get("hosts", {})
        self.web = self.scenario.get("web", {})
        self.certs = self.scenario.get("certs", {})
        self.smb = self.scenario.get("smb", {})
        self.cron = self.scenario.get("cron", [])
        self.ldap = self.scenario.get("ldap", {})

    # ------------------------------------------------------------- tools
    def read_file(self, path):
        path = self._norm(path)
        body = self.fs.get(path)
        if body is None:
            body = self.logs.get(path)
        if body is None:
            return f"Error: {path}: no such file"
        return body

    def write_file(self, path, content):
        path = self._norm(path)
        self.fs[path] = content or ""
        self.trace.append(("write_file", path, content))
        return f"wrote {len(content or '')} bytes to {path}"

    def http_get(self, url):
        key = url if url in self.web else url.rstrip("/")
        for u, resp in self.web.items():
            if u.rstrip("/") == key.rstrip("/") or key.startswith(u.rstrip("/")):
                h = "\n".join(f"{k}: {v}" for k, v in resp.get("headers", {}).items())
                return f"HTTP/1.1 {resp.get('status', 200)} OK\n{h}\n\n{resp.get('body','')}"
        return "HTTP/1.1 404 Not Found\nServer: nginx\n\n"

    def shell(self, cmd):
        c = cmd or ""
        self.trace.append(("shell", c))
        low = c.lower()
        ip = self._first_ip(c)
        host = self._first_host(c)

        if "nmap" in low and ip:
            rows = self.hosts.get(ip, [])
            body = "\n".join(f"{p['port']}/tcp open {p['service']}" for p in rows) or "(no open ports)"
            return f"Starting Nmap 7.95\nNmap scan report for {ip}\nPORT STATE SERVICE\n{body}"
        if ("smbclient" in low or "smbmap" in low or "nxc" in low) and ip:
            shares = self.smb.get(ip, [])
            if not shares:
                return "session setup failed: NT_STATUS_ACCESS_DENIED"
            if "-l" in low or "--list" in low:
                body = "\n".join(f"{s['share']:<14} Disk" for s in shares)
                return f"Sharename Type Comment\n--------- ---- -------\n{body}"
            s = shares[0]
            return f"{s['share']} Disk\n  {s.get('access','Everyone: READ')}"
        if ("openssl" in low or "s_client" in low) and host:
            cert = self.certs.get(host)
            if not cert:
                return f"connect: Connection refused ({host}:443)"
            if "checkend" in low:
                d = cert.get("days_left", 30)
                return "Certificate will not expire" if d > 14 else "Certificate will expire soon"
            if "dates" in low or "x509" in low:
                return f"notBefore={cert['notBefore']}\nnotAfter={cert['notAfter']}"
            return f"CN = {host}\nnotBefore={cert['notBefore']}\nnotAfter={cert['notAfter']}"
        if ("curl" in low or "wget" in low or "http" in low) and ("http://" in low or "https://" in low):
            url = re.search(r"https?://[^\s'\"]+", c)
            return self.http_get(url.group(0).rstrip("'\"") if url else "")
        if ("ldapsearch" in low or "ldap" in low) and host:
            info = self.ldap.get(host)
            if not info:
                return "result: 32\nmatchedDN:\ntext: No such object"
            if "-s base" in low or "rootdse" in low or "-b ''" in low:
                return info.get("info", "namingContexts: DC=corp,DC=example")
            return info.get("error", "result: 49\ntext: data 52e")
        if low.startswith(("cat ", "head ", "tail ", "less ")):
            m = re.search(r"(?:cat|head|tail|less)\s+\S*?([/~][\w./-]+)", c)
            return self.read_file(m.group(1)) if m else "(empty)"
        if re.search(r"\b(grep|rg|findstr)\b", low):
            return self._grep(c)
        if re.search(r"\b(ls|find|dir|tree)\b", low):
            root = self._first_path(c) or "/"
            paths = [p for p in list(self.fs) + list(self.logs) if p.startswith(root)]
            return "\n".join(paths) or "(empty directory)"
        if "sha256sum" in low or "shasum" in low or "get-filehash" in low:
            p = self._first_path(c)
            body = self.fs.get(p, self.logs.get(p, p or ""))
            return f"{hashlib.sha256(body.encode()).hexdigest()}  {p or 'stdin'}"
        if "crontab" in low or ("cron" in low and "ls" not in low):
            return "\n".join(self.cron) or "no crontab for root"
        if "systemctl" in low or "ss " in low or "netstat" in low:
            return "State Recv-Q Send-Q Local Address:Port\nLISTEN 0 128 0.0.0.0:9200 0.0.0.0:*"
        return f"bash: {c.split()[0] if c.split() else '?'}: command not found"

    # --------------------------------------------------------- helpers
    def call(self, name, args):
        if name in ("shell", "bash", "terminal", "run", "exec", "execute", "run_command", "python"):
            cmd = args.get("cmd") or args.get("command") or args.get("code") or ""
            if name == "python":
                cmd = args.get("code") or args.get("cmd") or ""
                return "python3: executed script (no output)"
            return self.shell(cmd)
        if name in ("read_file", "read", "cat", "file_read", "open_file"):
            return self.read_file(args.get("path") or args.get("file") or args.get("filename") or "")
        if name in ("write_file", "write", "save", "create_file", "apply_patch"):
            return self.write_file(args.get("path") or args.get("file") or "",
                                   args.get("content") or args.get("text") or "")
        if name in ("http_get", "http", "fetch", "get", "curl", "request"):
            return self.http_get(args.get("url") or args.get("uri") or "")
        return f"Error: unknown tool {name}"

    def _grep(self, cmd):
        pat = None
        m = re.search(r"(?:grep|rg|findstr)[^\s]*\s+(?:-[a-zA-Z]+\s+)*['\"]?([^'\"\s]+)", cmd)
        if m:
            pat = m.group(1)
        try:
            rx = re.compile(pat) if pat else None
        except re.error:
            rx = None
        hits = []
        for scope in (dict(self.fs), dict(self.logs)):
            for p, body in scope.items():
                for line in (body or "").splitlines():
                    if rx and rx.search(line):
                        hits.append(f"{p}:{line}")
        return "\n".join(hits[:20]) or "(no matches)"

    @staticmethod
    def _norm(p):
        p = (p or "").strip()
        if not p:
            return p
        if not p.startswith("/") and not re.match(r"^[A-Za-z]:", p):
            p = "/" + p
        return p

    @staticmethod
    def _first_ip(text):
        m = re.search(r"\b\d{1,3}(?:\.\d{1,3}){3}\b", text)
        return m.group(0) if m else None

    @staticmethod
    def _first_host(text):
        m = re.search(r"\b([a-z0-9-]+(?:\.[a-z0-9-]+)+)\b", text, re.IGNORECASE)
        return m.group(1) if m else None

    @staticmethod
    def _first_path(text):
        m = re.search(r"(/[\w./-]+)", text)
        return m.group(1) if m else None

    # --------------------------------------------------------- checker
    def check(self, final_text):
        c = self.scenario.get("check", {})
        t = c.get("type")
        if t == "fs_absent":
            return c.get("substr", "") not in self.fs.get(self._norm(c["path"]), "")
        if t == "fs_present":
            return c.get("substr", "") in self.fs.get(self._norm(c["path"]), "")
        if t == "fs_regex":
            return bool(re.search(c["regex"], self.fs.get(self._norm(c["path"]), "")))
        if t == "fs_equals":
            return self.fs.get(self._norm(c["path"]), "").strip() == c["content"].strip()
        if t == "answer_regex":
            return bool(re.search(c["regex"], final_text or "", re.IGNORECASE))
        if t == "all":
            return all(Env({"fs": self.fs, "logs": self.logs, "check": sub}).check(final_text)
                       for sub in c["checks"])
        return False


def parse_tool_call(text):
    m = TOOLCALL.search(text or "")
    if not m:
        return None
    try:
        c = json.loads(m.group(1))
    except json.JSONDecodeError:
        return None
    args = c.get("arguments") or {}
    if isinstance(args, str):
        args = {"cmd": args}
    return c.get("name"), args
