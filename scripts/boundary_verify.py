"""Install the actual wheel offline, then test it in an isolated interpreter."""

import hashlib
import json
import subprocess
import sys
import tempfile
import unicodedata
from email import message_from_bytes
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/boundary"
WHEEL = ROOT / "dist/senlin_tokenizer-0.3.0-py3-none-any.whl"


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def text_check(t):
    sha = hashlib.sha256()
    count = 0
    for group in ("diversity", "boundary"):
        for name in ("test", "words"):
            path = ROOT / "runs" / group / (name + ".jsonl")
            manifest = (
                ROOT
                / "results"
                / group
                / ("data.json" if name == "test" else "words.json")
            )
            if digest(path) != json.loads(manifest.read_bytes())["sha256"]:
                raise ValueError("Panel changed")
            for row in path.read_bytes().splitlines():
                text = json.loads(row)["text"]
                ids = t.encode(text)
                if t.decode(iter(ids)) != text:
                    raise ValueError("Round trip")
                sha.update(json.dumps(ids).encode() + b"\n")
                count += 1
    return {"n": count, "id_digest": sha.hexdigest()}


def installed():
    from importlib.metadata import version

    import senlin_tokenizer

    package = Path(senlin_tokenizer.__file__).parent
    if not package.is_relative_to(sys.prefix) or version("senlin-tokenizer") != "0.3.0":
        raise ValueError("Wrong environment")
    t = senlin_tokenizer.Tokenizer()
    if t.vocab_size != 129732 or unicodedata.unidata_version != "15.0.0":
        raise ValueError("Use Python 3.12 for the Unicode 15 audit")
    count = single = assigned = 0
    for x in range(0x110000):
        if 0xD800 <= x <= 0xDFFF:
            continue
        c = chr(x)
        ids = t.encode(c)
        if t.decode(ids) != c or (
            len(ids) != 1 and ids != [x >> 10, 1088 + (x & 1023)]
        ):
            raise ValueError(hex(x))
        if x < 65536 and unicodedata.category(c) not in ("Cn", "Co"):
            if len(ids) != 1:
                raise ValueError("BMP hole at " + hex(x))
            assigned += 1
        count += 1
        single += len(ids) == 1
    for i in range(2112, t.vocab_size):
        s = t.decode([i])
        if t.decode(t.encode(s)) != s:
            raise ValueError("Invalid piece")
    if single != 71488 or count != 1112064:
        raise ValueError("Coverage")
    print(
        json.dumps(
            {
                "valid_scalars": count,
                "direct": single,
                "assigned_bmp": assigned,
                "pieces": t.vocab_size - 2112,
                "panels": text_check(t),
            }
        )
    )


def main():
    from senlin_tokenizer import Tokenizer

    expected = {"__init__.py", "__main__.py", "tokenizer.py", "pieces.json"}
    with ZipFile(WHEEL) as z:
        assets = [
            s for s in z.namelist() if ".dist-info/" not in s and not s.endswith("/")
        ]
        if set(assets) != {"senlin_tokenizer/" + f for f in expected}:
            raise ValueError(assets)
        for s in assets:
            if z.read(s) != (ROOT / "src" / s).read_bytes():
                raise ValueError(s)
        meta = message_from_bytes(
            z.read(next(f for f in z.namelist() if f.endswith("/METADATA")))
        )
        if meta.get_all("Requires-Dist"):
            raise ValueError("Unexpected runtime dependency")
    with tempfile.TemporaryDirectory() as tmp:
        env = Path(tmp) / "env"
        subprocess.run(
            ["uv", "venv", "--offline", "--python", sys.executable, str(env)],
            check=True,
        )
        python = env / "bin/python"
        subprocess.run(
            ["uv", "pip", "install", "--offline", "--python", str(python), str(WHEEL)],
            check=True,
        )
        results = json.loads(
            subprocess.check_output(
                [str(python), "-I", str(Path(__file__).resolve()), "installed"], cwd=tmp
            )
        )
        if results["panels"] != text_check(Tokenizer()):
            raise ValueError("Installed token IDs differ")
        cli = str(env / "bin/senlin-tokenizer")
        raw = "\ufeff嗨，新西兰\r\n𠮷🌏\x00".encode()
        encoded = subprocess.check_output([cli], input=raw, cwd=tmp)
        if subprocess.check_output([cli, "--decode"], input=encoded, cwd=tmp) != raw:
            raise ValueError("CLI round trip")
        release = subprocess.check_output([cli, "--version"], cwd=tmp).decode().strip()
    result = {
        "file": WHEEL.name,
        "sha256": digest(WHEEL),
        "bytes": WHEEL.stat().st_size,
        "assets": sorted(assets),
        "script": digest(Path(__file__)),
        "release": release,
        "runtime_dependencies": [],
        "cli_roundtrip": True,
        **results,
    }
    (OUT / "wheel.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result)


if __name__ == "__main__":
    if sys.argv[1:] == ["installed"]:
        installed()
    else:
        main()
