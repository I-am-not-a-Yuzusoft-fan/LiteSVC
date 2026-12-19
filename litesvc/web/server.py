"""Loopback desktop server. Inputs stay on this machine."""

import json
import os
import re
import secrets
import subprocess
import sys
import threading
import webbrowser
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit
from .library import (
    humming_ready,
    lead_ready,
    activity_ready,
    compatible65,
    V6_SETTINGS,
    V6_EXTRA,
    v6_ready,
    ROOT,
    RUNS,
    files,
    options,
    read,
    save,
    voices,
)

HERE = Path(__file__).parent
TOKEN = secrets.token_hex(24)
LOCK = threading.Lock()
EXPORTS = ("mix.mp3", "mix.wav", "vocal.wav", "lead.wav", "backing.wav")
current = None


def job_path(key):
    if not re.fullmatch(r"\d{8}-\d{6}-[a-f0-9]{6}", key):
        raise ValueError("任务编号无效")
    d = RUNS / key
    if d.resolve().parent != RUNS.resolve() or not (d / "request.json").is_file():
        raise ValueError("任务不存在")
    return d


def finished(child, d, stream):
    global current
    code = child.wait()
    stream.close()
    with LOCK:
        status = "已停止" if current["cancel"] else "失败" if code else "已完成"
        save(d / "state.json", dict(status=status))
        current = None


def studio_voices():
    """Expose only V3.6 and complete, independent V6.5 diction bundles."""
    return {
        key: voice
        for key, voice in voices().items()
        if "checkpoint" not in voice
        or (
            compatible65(voice)
            and voice.get("diction36")
            and (voice["bundle"] / "transitions36.pt").is_file()
        )
    }


def studio_options(data):
    version = data.get("version")
    if version not in ("3.6", "6.5"):
        raise ValueError("旧版本已停用，请重新选择 V6.5 咬字增强或 V3.6 及兼容角色")
    if version == "6.5" and data.get("action") != "split":
        data = dict(data, diction36=True)
    return options(data, studio_voices())


def start(data):
    global current
    cfg = studio_options(data)
    with LOCK:
        if current:
            raise ValueError("已有任务运行中，请等待或停止当前任务")
        key = datetime.now().strftime("%Y%m%d-%H%M%S-") + secrets.token_hex(3)
        d = RUNS / key
        d.mkdir(parents=True)
        save(d / "request.json", cfg)
        stream = (d / "run.log").open("wb")
        try:
            child = subprocess.Popen(
                [sys.executable, "-u", "-m", "litesvc.web.worker", str(d)],
                cwd=ROOT,
                env={**os.environ, "PYTHONUTF8": "1"},
                stdout=stream,
                stderr=subprocess.STDOUT,
            )
        except OSError:
            stream.close()
            raise
        current = dict(key=key, child=child, cancel=False)
        threading.Thread(target=finished, args=(child, d, stream), daemon=True).start()
    return dict(key=key)


def lyric_summary(d):
    messages = []
    for folder, label in (("cleaned", "训练"), ("cover-lyrics", "翻唱")):
        records = []
        for path in (d / folder).rglob("*.json"):
            try:
                lines = read(path)["lines"]
                if isinstance(lines, list):
                    records.extend(r for r in lines if isinstance(r, dict))
            except (OSError, ValueError, TypeError, KeyError):
                continue
        if records:
            verified = sum(r.get("timing") == "verified" for r in records)
            skipped = sum(r.get("status") == "skipped" for r in records)
            review = sum(r.get("status") == "review" for r in records)
            timing = (
                f"，双重验证 {verified} 行"
                if any("timing" in r for r in records)
                else ""
            )
            messages.append(
                f"{label}歌词对齐 {len(records) - skipped}/{len(records)} 行{timing}，待复核 {review} 行，跳过 {skipped} 行"
            )
    return messages


def describe(d):
    cfg = read(d / "request.json")
    with LOCK:
        active = bool(current and current["key"] == d.name)
        status = (
            "处理中"
            if active
            else read(d / "state.json")["status"]
            if (d / "state.json").exists()
            else "已中断"
        )
    log = d / "run.log"
    text = ""
    if log.exists():
        with log.open("rb") as f:
            f.seek(max(0, log.stat().st_size - 4096))
            text = f.read().decode("utf8", errors="replace")
    return dict(
        key=d.name,
        path=str(d),
        status=status,
        active=active,
        log=text,
        config=cfg,
        lyric_summary=[] if active else lyric_summary(d),
        results=[f for f in EXPORTS if (d / f).exists() and not active],
        trained=(d / "voice-ready.json").exists(),
    )


def catalog():
    from .stems import karaoke_ready

    parent = ROOT.parent
    models = [
        dict(
            id=k,
            name=v["name"],
            labels=v["labels"],
            compact=v.get("compact", False),
            v6=v.get("v6", False),
            v65=compatible65(v),
            diction36=v.get("diction36", False),
            role=v.get("role"),
            frontend=v.get("settings", {}).get("frontend"),
            only6="checkpoint" in v,
            content=v.get("settings", {}).get("content"),
        )
        for k, v in studio_voices().items()
    ]
    jobs = []
    for p in sorted(RUNS.glob("*/request.json"), reverse=True):
        if len(jobs) == 50:
            break
        if not re.fullmatch(r"\d{8}-\d{6}-[a-f0-9]{6}", p.parent.name):
            continue
        c = read(p)
        jobs.append(
            dict(
                id=p.parent.name,
                action=c["action"],
                title=Path(c.get("source", c.get("role", ""))).name,
            )
        )
    return dict(
        models=models,
        v6Settings=V6_SETTINGS,
        v6Extra=V6_EXTRA,
        v6Ready=v6_ready(),
        hummingReady=humming_ready(),
        activityReady=activity_ready(),
        leadReady=lead_ready() and humming_ready(),
        karaokeReady=karaoke_ready(),
        songs=[str(p) for p in files(parent / "music")],
        folders=[
            str(p) for p in sorted((parent / "characters").glob("*")) if p.is_dir()
        ],
        jobs=jobs,
        active=current["key"] if current else None,
    )


def api(data):
    cmd = data["cmd"]
    if cmd == "catalog":
        return catalog()
    if cmd == "start":
        return start(data)
    if cmd == "pick":
        kind = data["kind"]
        if kind not in ("song", "folder", "lyrics"):
            raise ValueError("无效选择")
        p = subprocess.run(
            [sys.executable, "-X", "utf8", str(HERE / "picker.py"), kind],
            capture_output=True,
        )
        if p.returncode:
            raise ValueError("无法打开系统选择框，请直接输入完整路径")
        return dict(path=p.stdout.decode("utf8").strip())
    d = job_path(data["key"])
    if cmd == "status":
        return describe(d)
    if cmd == "open":
        os.startfile(str(d))
        return {}
    if cmd == "stop":
        with LOCK:
            if current and current["key"] == d.name:
                current["cancel"] = True
                current["child"].terminate()
        return {}
    raise ValueError("未知操作")


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def valid(self):
        return self.headers.get("Host") == f"127.0.0.1:{self.server.server_port}"

    def send(self, body, mime="application/json", status=200):
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        if (
            not self.valid()
            or self.path != "/api"
            or self.headers.get("X-Studio") != TOKEN
        ):
            return self.send_error(403)
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 32768:
                raise ValueError("请求大小无效")
            data = api(json.loads(self.rfile.read(size)))
            self.send(json.dumps(data).encode())
        except (
            KeyError,
            ValueError,
            TypeError,
            OSError,
            AttributeError,
            OverflowError,
        ) as e:
            self.send(json.dumps(dict(error=str(e))).encode(), status=400)

    def do_GET(self):
        if not self.valid():
            return self.send_error(403)
        path = urlsplit(self.path).path
        if path == "/":
            return self.send(
                (HERE / "index.html")
                .read_bytes()
                .replace(b"__TOKEN__", TOKEN.encode()),
                "text/html; charset=utf-8",
            )
        if path in ("/studio.js", "/studio.css"):
            return self.send(
                (HERE / path[1:]).read_bytes(),
                "text/javascript" if path.endswith("js") else "text/css",
            )
        parts = path.split("/")
        if (
            len(parts) != 5
            or parts[1] != "audio"
            or parts[2] != TOKEN
            or parts[4] not in EXPORTS
        ):
            return self.send_error(404)
        try:
            d = job_path(parts[3])
            p = d / parts[4]
            if p.resolve().parent != d.resolve():
                raise ValueError
            with p.open("rb") as f:
                size = os.fstat(f.fileno()).st_size
                rg = re.fullmatch(r"bytes=(\d+)-(\d*)", self.headers.get("Range", ""))
                a, b = (
                    (int(rg[1]), min(int(rg[2] or size - 1), size - 1))
                    if rg
                    else (0, size - 1)
                )
                if not 0 <= a <= b < size:
                    return self.send_error(416)
                self.send_response(206 if rg else 200)
                self.send_header("Accept-Ranges", "bytes")
                self.send_header("Cross-Origin-Resource-Policy", "same-origin")
                self.send_header(
                    "Content-Type", "audio/mpeg" if p.suffix == ".mp3" else "audio/wav"
                )
                if rg:
                    self.send_header("Content-Range", f"bytes {a}-{b}/{size}")
                self.send_header("Content-Length", str(b - a + 1))
                self.end_headers()
                f.seek(a)
                while a <= b:
                    block = f.read(min(b - a + 1, 65536))
                    if not block:
                        break
                    self.wfile.write(block)
                    a += len(block)
        except ConnectionError:
            pass
        except (ValueError, OSError):
            self.send_error(404)


def serve(args):
    from http.client import HTTPConnection

    try:
        server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    except OSError:
        if args.no_browser:
            raise
        # Reopen this desktop app when launched twice.
        conn = HTTPConnection("127.0.0.1", args.port, timeout=2)
        try:
            conn.request("GET", "/")
            if b'<meta name="studio" content="' not in conn.getresponse().read(2048):
                raise ValueError("端口已被占用，请用 --port 指定其他端口")
        finally:
            conn.close()
        webbrowser.open(f"http://127.0.0.1:{args.port}/")
        return
    url = f"http://127.0.0.1:{server.server_port}/"
    print("LiteSVC Studio", url, flush=True)
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        with LOCK:
            if current:
                current["child"].terminate()
        server.server_close()
