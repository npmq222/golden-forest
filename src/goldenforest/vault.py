"""
Sealed files: bytes encrypted to a public certificate, readable only with the private key that Quang keeps.

    encrypt(data, path, cert)   write `data` encrypted; the plain bytes never touch the disk
    decrypt(path, key)          the plain bytes (OpenSSL asks for the key's passphrase on the terminal)
    keygen(key, cert)           make the pair; OpenSSL asks for a new passphrase on the terminal

Format: CMS with AES-256-GCM (a changed file does not decrypt) and an RSA-4096 OAEP recipient, made by the `openssl` that
comes with Git for Windows, so any OpenSSL 3 can open the files without this repository:

    openssl cms -decrypt -binary -inform DER -in FILE.cms -inkey KEY.pem -out FILE

Losing the private key or its passphrase loses the data.
"""

import os
import shutil
import subprocess
from pathlib import Path

_GIT = Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "Git"


def openssl() -> str:
    """Git's OpenSSL first: a scheduled task does not have Git Bash's PATH."""
    for p in (_GIT / "ucrt64/bin/openssl.exe", _GIT / "mingw64/bin/openssl.exe", _GIT / "usr/bin/openssl.exe"):
        if p.exists():
            return str(p)
    found = shutil.which("openssl")
    if not found:
        raise FileNotFoundError("openssl not found (it comes with Git for Windows)")
    return found


def encrypt(data: bytes, path: str | Path, cert: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    r = subprocess.run([openssl(), "cms", "-encrypt", "-binary", "-aes-256-gcm", "-outform", "DER", "-out", str(part),
                        "-recip", str(cert), "-keyopt", "rsa_padding_mode:oaep"], input=data, capture_output=True,
                       creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    if r.returncode or not part.exists() or part.stat().st_size < len(data):
        part.unlink(missing_ok=True)
        raise RuntimeError(f"encryption failed: {r.stderr.decode(errors='replace')[:500]}")
    part.replace(path)


def decrypt(path: str | Path, key: str | Path) -> bytes:
    r = subprocess.run([openssl(), "cms", "-decrypt", "-binary", "-inform", "DER", "-in", str(path), "-inkey", str(key)],
                       stdout=subprocess.PIPE)
    if r.returncode:
        raise RuntimeError(f"{path}: wrong key or damaged file")
    return r.stdout


def keygen(key: str | Path, cert: str | Path, extra: tuple[str, ...] = ()) -> None:
    """Never replaces an existing key or certificate: files sealed to the old one would be lost."""
    for p in (key, cert):
        if Path(p).exists():
            raise FileExistsError(f"{p} exists; not replaced")
    env = {k: v for k, v in os.environ.items() if k != "OPENSSL_CONF"}
    r = subprocess.run([openssl(), "req", "-x509", "-newkey", "rsa:4096", "-days", "36500", "-subj",
                        "/CN=golden-forest holdout", "-keyout", str(key), "-out", str(cert), *extra], env=env)
    if r.returncode or not Path(cert).exists():
        raise RuntimeError("key not created")
