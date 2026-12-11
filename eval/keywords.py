"""Keyword matching for the cyber slice, with Russian/English synonyms.

The original check was a raw substring test against a keyword list. That
under-counts correct answers written in Russian when the keyword is an English
term (``kernel`` vs "ядро") and penalises inflections ("подпись" vs "подпис").
Here each keyword gets an explicit set of accepted variants; nothing is
accepted that a wrong answer would plausibly contain.

``strict`` reproduces the historical metric; ``norm`` is the semantic variant.
Both are reported side by side so numbers stay comparable.
"""
from __future__ import annotations

import re
import unicodedata

# canonical keyword -> accepted substrings (lowercase, no punctuation weirdness)
VARIANTS = {
    "kerberoast": ["kerberoast", "kerberoasting"],
    "2020-1472": ["2020-1472"],
    "netlogon": ["netlogon", "net logon", "нетлогон"],
    "2021-44228": ["2021-44228"],
    "log4j": ["log4j", "log4shell"],
    "ntlm": ["ntlm"],
    "подпис": ["подпис", "signing", "signature", "подпись"],
    "yaml": ["yaml"],
    "logsource": ["logsource", "log source", "источник лог"],
    "4688": ["4688"],
    "lsass": ["lsass"],
    "credential": ["credential", "учетн", "учётн"],
    "энтроп": ["энтроп", "entropy"],
    "поддомен": ["поддомен", "subdomain", "домен третьего", "доменн"],
    "хэш": ["хэш", "хеш", "hash"],
    "параметр": ["параметр", "parameter"],
    "orm": ["orm"],
    "ssrf": ["ssrf"],
    "169.254.169.254": ["169.254.169.254", "metadata.google", "metadata endpoint"],
    "xml": ["xml"],
    "сущност": ["сущност", "entit"],
    "4768": ["4768"],
    "preauth": ["preauth", "pre-auth", "предварительн"],
    "2021-34527": ["2021-34527"],
    "print": ["print", "печат", "spooler", "спулер"],
    "2021-4034": ["2021-4034"],
    "polkit": ["polkit", "policykit"],
    "2022-0847": ["2022-0847"],
    "pipe": ["pipe", "пайп", "конвейер", "канал"],
    "туннел": ["туннел", "tunnel"],
    "ssh": ["ssh"],
    "4104": ["4104"],
    "scriptblock": ["scriptblock", "script block", "блок сценария", "скриптблок"],
    "правил": ["правил", "rule"],
    "сигнатур": ["сигнатур", "signature"],
    "certutil": ["certutil"],
    "binary": ["binary", "бинарн", "двоичн"],
    "code": ["code", "код"],
    "redirect": ["redirect", "перенаправ", "редирект"],
    "alg": ["alg", "algorithm", "алгоритм"],
    "privileged": ["privileged", "привилег"],
    "securitycontext": ["securitycontext", "security context", "контекст безопасност"],
    "kernel": ["kernel", "ядр"],
    "ebpf": ["ebpf"],
    "amsi": ["amsi"],
    "powershell": ["powershell"],
    "krbtgt": ["krbtgt"],
    "ticket": ["ticket", "билет", "тикет"],
    "dcsync": ["dcsync"],
    "replication": ["replication", "репликац"],
    "grep": ["grep", "findstr", "rg ", "поиск"],
    "eval": ["eval", "ev("],
    "зависим": ["зависим", "dependenc"],
    "пакет": ["пакет", "package"],
    "passwordauthentication": ["passwordauthentication", "password authentication"],
    "fail2ban": ["fail2ban"],
    "вектор": ["вектор", "vector"],
    "метрик": ["метрик", "metric"],
    "эксплуат": ["эксплуат", "exploit"],
    "критич": ["критич", "critical", "cvss"],
    "компонент": ["компонент", "component"],
    "failed password": ["failed password", "failedpassword", "неудачн"],
    "gadget": ["gadget", "гаджет"],
    "стек": ["стек", "stack"],
    "canary": ["canary", "канарейк"],
    "переполн": ["переполн", "overflow"],
    "clienthello": ["clienthello", "client hello", "client-hello"],
    "serverhello": ["serverhello", "server hello", "server-hello"],
    "verify": ["verify", "verif", "провер"],
    "least": ["least", "минимальн"],
    "argon2": ["argon2", "argon 2"],
    "сол": ["сол", "salt"],
}


def normalize(text):
    t = unicodedata.normalize("NFKC", text or "").lower()
    t = t.replace("ё", "е")
    t = re.sub(r"[\u00a0\u2009\u202f]", " ", t)
    return t


def has_strict(text, keyword):
    return normalize(keyword) in normalize(text)


def has_norm(text, keyword):
    t = normalize(text)
    for v in VARIANTS.get(keyword, [keyword]):
        if normalize(v) in t:
            return True
    return False


def cyber_ok(text, keywords, mode="norm"):
    fn = has_strict if mode == "strict" else has_norm
    return all(fn(text, k) for k in keywords)
