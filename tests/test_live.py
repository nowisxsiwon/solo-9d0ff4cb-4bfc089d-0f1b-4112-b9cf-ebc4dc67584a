"""Live multi-process tests: two uvicorn processes share one data dir.

Covers: concurrent chunk uploads (incl. duplicate and conflicting content),
concurrent finalize from both processes, kill/restart mid-upload, and that
published packages remain downloadable after restarts.

Run:  .venv/bin/python -m pytest tests/test_live.py -v
"""
import hashlib
import os
import random
import socket
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import pytest

ROOT = Path(__file__).resolve().parents[1]
CHUNK = 1024 * 1024


def free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


class Server:
    def __init__(self, data_dir: Path, log_dir: Path):
        self.port = free_port()
        self.base = f"http://127.0.0.1:{self.port}"
        env = dict(os.environ, DATA_DIR=str(data_dir),
                   PYTHONPATH=str(ROOT) + os.pathsep +
                   os.environ.get("PYTHONPATH", ""))
        self.log = open(log_dir / f"server-{self.port}.log", "wb")
        self.proc = subprocess.Popen(
            [sys.executable, "-m", "uvicorn", "app.main:app",
             "--host", "127.0.0.1", "--port", str(self.port)],
            env=env, cwd=str(ROOT), stdout=self.log, stderr=subprocess.STDOUT,
        )

    def wait_ready(self, timeout=30.0):
        deadline = time.time() + timeout
        while time.time() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(f"server on {self.port} exited early")
            try:
                if httpx.get(self.base + "/api/health", timeout=1).status_code == 200:
                    return
            except Exception:
                pass
            time.sleep(0.2)
        raise TimeoutError(f"server on {self.port} not ready")

    def kill(self):
        self.proc.kill()
        self.proc.wait()
        self.log.close()

    def stop(self):
        self.proc.terminate()
        self.proc.wait(timeout=10)
        self.log.close()


def sha256(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def create_task(client: httpx.Client, base: str, data: bytes) -> str:
    r = client.post(f"{base}/api/tasks", json={
        "filename": "diag.tar.gz", "size": len(data), "sha256": sha256(data)})
    assert r.status_code == 201, r.text
    return r.json()["task_id"]


def put_chunk(client: httpx.Client, base: str, tid: str, i: int, payload: bytes):
    return client.put(f"{base}/api/tasks/{tid}/chunks/{i}", content=payload)


def test_two_processes_concurrent_upload_and_finalize(tmp_path):
    data_dir = tmp_path / "data"
    s1, s2 = Server(data_dir, tmp_path), Server(data_dir, tmp_path)
    try:
        s1.wait_ready()
        s2.wait_ready()
        data = random.Random(7).randbytes(5 * CHUNK + 999)  # 6 chunks
        chunks = [data[i:i + CHUNK] for i in range(0, len(data), CHUNK)]

        with httpx.Client(timeout=30) as client:
            tid = create_task(client, s1.base, data)

            # 两个进程并发上传：正常分块 + 同内容重复分块
            jobs = []
            for i, c in enumerate(chunks):
                jobs.append((s1.base if i % 2 == 0 else s2.base, i, c))
            # 同内容重传（打到另一个进程）
            for i in range(3):
                jobs.append((s2.base if i % 2 == 0 else s1.base, i, chunks[i]))

            def send(job):
                base, i, payload = job
                return put_chunk(client, base, tid, i, payload)

            with ThreadPoolExecutor(max_workers=9) as ex:
                results = list(ex.map(send, jobs))
            assert all(r.status_code == 200 for r in results), \
                [r.text for r in results]

            st = client.get(f"{s2.base}/api/tasks/{tid}").json()
            assert st["received_count"] == 6 and st["missing_chunks"] == []

            # 异内容重传：拒绝且保留原块
            evil = bytearray(chunks[0])
            evil[0] ^= 0xFF
            r = put_chunk(client, s2.base, tid, 0, bytes(evil))
            assert r.status_code == 409

            # 两个进程并发提交同一任务
            with ThreadPoolExecutor(max_workers=2) as ex:
                futs = [ex.submit(client.post, f"{b}/api/tasks/{tid}/finalize")
                        for b in (s1.base, s2.base)]
                finals = [f.result() for f in futs]
            assert all(r.status_code == 200 for r in finals), \
                [r.text for r in finals]
            assert all(r.json()["state"] == "published" for r in finals)

            # 两个进程下载到的成品一致且正确；磁盘上只有一份成品
            for base in (s1.base, s2.base):
                dl = client.get(f"{base}/api/tasks/{tid}/download")
                assert dl.status_code == 200 and dl.content == data
            published = list((data_dir / "published").iterdir())
            assert len(published) == 1
            assert published[0].read_bytes() == data
    finally:
        s1.stop()
        s2.stop()


def test_kill_restart_mid_upload_and_published_survives(tmp_path):
    data_dir = tmp_path / "data"
    data = random.Random(11).randbytes(3 * CHUNK + 1)  # 4 chunks
    chunks = [data[i:i + CHUNK] for i in range(0, len(data), CHUNK)]

    s1 = Server(data_dir, tmp_path)
    s1.wait_ready()
    with httpx.Client(timeout=30) as client:
        tid = create_task(client, s1.base, data)
        assert put_chunk(client, s1.base, tid, 0, chunks[0]).status_code == 200
        assert put_chunk(client, s1.base, tid, 1, chunks[1]).status_code == 200
    s1.kill()  # 模拟进程崩溃（kill -9）

    s2 = Server(data_dir, tmp_path)
    try:
        s2.wait_ready()
        with httpx.Client(timeout=30) as client:
            st = client.get(f"{s2.base}/api/tasks/{tid}").json()
            assert st["received_chunks"] == [0, 1]  # 已收分块保留
            assert put_chunk(client, s2.base, tid, 2, chunks[2]).status_code == 200
            assert put_chunk(client, s2.base, tid, 3, chunks[3]).status_code == 200
            r = client.post(f"{s2.base}/api/tasks/{tid}/finalize")
            assert r.status_code == 200 and r.json()["state"] == "published"
    finally:
        s2.kill()  # 发布后再崩溃

    s3 = Server(data_dir, tmp_path)
    try:
        s3.wait_ready()
        with httpx.Client(timeout=30) as client:
            dl = client.get(f"{s3.base}/api/tasks/{tid}/download")
            assert dl.status_code == 200 and dl.content == data  # 已发布仍可下载
    finally:
        s3.stop()


def test_concurrent_duplicate_same_chunk_across_processes(tmp_path):
    """Same chunk, same content, raced from two processes: all 200, one record."""
    data_dir = tmp_path / "data"
    s1, s2 = Server(data_dir, tmp_path), Server(data_dir, tmp_path)
    try:
        s1.wait_ready()
        s2.wait_ready()
        data = random.Random(3).randbytes(CHUNK)
        with httpx.Client(timeout=30) as client:
            tid = create_task(client, s1.base, data)
            with ThreadPoolExecutor(max_workers=2) as ex:
                r1 = ex.submit(put_chunk, client, s1.base, tid, 0, data)
                r2 = ex.submit(put_chunk, client, s2.base, tid, 0, data)
                results = [r1.result(), r2.result()]
            assert all(r.status_code == 200 for r in results)
            st = client.get(f"{s1.base}/api/tasks/{tid}").json()
            assert st["received_chunks"] == [0]
            assert client.post(f"{s2.base}/api/tasks/{tid}/finalize").json()[
                "state"] == "published"
            assert client.get(f"{s1.base}/api/tasks/{tid}/download").content == data
    finally:
        s1.stop()
        s2.stop()


def _published_candidates(data_dir, tid):
    p = data_dir / "published" / tid
    return p.exists()


def test_interleaved_cancel_upload_finalize_across_processes(tmp_path):
    """Two processes interleave upload / finalize / cancel on one task.

    Required outcomes: after cancellation completes there are no late chunk
    files or rows left; a cancelled task can never be published; a task that
    wins the finalize race stays published and downloadable (cancel refused).
    """
    data_dir = tmp_path / "data"
    s1, s2 = Server(data_dir, tmp_path), Server(data_dir, tmp_path)
    try:
        s1.wait_ready()
        s2.wait_ready()
        data = random.Random(5).randbytes(4 * CHUNK + 17)  # 5 chunks
        chunks = [data[i:i + CHUNK] for i in range(0, len(data), CHUNK)]
        with httpx.Client(timeout=30) as client:
            tid = create_task(client, s1.base, data)

            # 先传两块，制造“上传中”状态
            assert put_chunk(client, s1.base, tid, 0, chunks[0]).status_code == 200
            assert put_chunk(client, s2.base, tid, 1, chunks[1]).status_code == 200

            # 交错：剩余块上传、提交、撤销同时打到两个进程
            def upload_rest():
                outs = []
                for i in range(2, len(chunks)):
                    outs.append(put_chunk(client, s1.base if i % 2 else s2.base,
                                          tid, i, chunks[i]).status_code)
                return outs

            with ThreadPoolExecutor(max_workers=3) as ex:
                f_up = ex.submit(upload_rest)
                f_cancel = ex.submit(client.post, f"{s2.base}/api/tasks/{tid}/cancel")
                f_final = ex.submit(client.post, f"{s1.base}/api/tasks/{tid}/finalize")
                up_statuses = f_up.result()
                cancel_r = f_cancel.result()
                final_r = f_final.result()

            st = client.get(f"{s1.base}/api/tasks/{tid}").json()

            if st["state"] == "cancelled":
                # 撤销胜出：撤销完成后无迟到分块残留
                assert cancel_r.status_code == 200
                assert st["cleanup_pending_count"] == 0
                assert st["received_chunks"] == []
                chunk_dir = data_dir / "chunks" / tid
                assert not chunk_dir.exists() or list(chunk_dir.iterdir()) == []
                # 已撤销任务永远不能发布
                assert client.post(
                    f"{s2.base}/api/tasks/{tid}/finalize").status_code == 409
                assert not _published_candidates(data_dir, tid)
                # 重复撤销返回当前清理状态（幂等）
                again = client.post(f"{s1.base}/api/tasks/{tid}/cancel")
                assert again.status_code == 200
                assert again.json()["state"] == "cancelled"
            else:
                # 提交先于撤销完成：任务保持已发布、可下载，撤销被拒绝
                assert st["state"] == "published"
                assert final_r.status_code == 200
                assert cancel_r.status_code == 409
                assert client.get(
                    f"{s2.base}/api/tasks/{tid}/download").content == data
                assert _published_candidates(data_dir, tid)
                # 此后仍不可撤销
                assert client.post(
                    f"{s1.base}/api/tasks/{tid}/cancel").status_code == 409

            # 上传请求的返回只能是 2xx（上传中被接受）或 409（已被撤销/发布拒绝）
            assert all(code in (200, 409) for code in up_statuses)
    finally:
        s1.stop()
        s2.stop()


def test_cancel_while_chunks_in_flight_leaves_no_late_chunks(tmp_path):
    """Repeated cancel races against a continuous chunk stream from the
    other process: once cancellation reports 'cancelled', nothing may be
    left behind and no later chunk can sneak in."""
    data_dir = tmp_path / "data"
    s1, s2 = Server(data_dir, tmp_path), Server(data_dir, tmp_path)
    try:
        s1.wait_ready()
        s2.wait_ready()
        data = random.Random(13).randbytes(8 * CHUNK + 3)  # 9 chunks
        chunks = [data[i:i + CHUNK] for i in range(0, len(data), CHUNK)]
        with httpx.Client(timeout=60) as client:
            tid = create_task(client, s1.base, data)
            stop = {"v": False}

            def stream_uploads():
                # 多轮重放，制造大量迟到/重复请求
                for _ in range(3):
                    for i, c in enumerate(chunks):
                        if stop["v"]:
                            return
                        put_chunk(client, s1.base, tid, i, c)

            with ThreadPoolExecutor(max_workers=2) as ex:
                f_up = ex.submit(stream_uploads)
                # 尽快在另一进程发起撤销
                cancel_r = client.post(f"{s2.base}/api/tasks/{tid}/cancel")
                stop["v"] = True
                f_up.result()

            assert cancel_r.status_code == 200
            st = client.get(f"{s2.base}/api/tasks/{tid}").json()
            assert st["state"] == "cancelled"
            assert st["cleanup_pending_count"] == 0
            chunk_dir = data_dir / "chunks" / tid
            assert not chunk_dir.exists() or list(chunk_dir.iterdir()) == []

            # 撤销完成后的迟到分块必须被拒绝，且不会产生任何文件/行
            late = put_chunk(client, s1.base, tid, 0, chunks[0])
            assert late.status_code == 409
            assert not chunk_dir.exists() or list(chunk_dir.iterdir()) == []
            st2 = client.get(f"{s1.base}/api/tasks/{tid}").json()
            assert st2["state"] == "cancelled" and st2["received_count"] == 0
            assert client.post(
                f"{s2.base}/api/tasks/{tid}/finalize").status_code == 409
    finally:
        s1.stop()
        s2.stop()


def test_cleanup_interrupted_by_kill_then_resumed(tmp_path):
    """A task stuck in 'cancelling' (chunk files made undeletable) survives a
    kill -9; after restart the UI/API still reports pending (no false reclaim)
    and a retry drives cleanup to completion."""
    data_dir = tmp_path / "data"
    data = random.Random(17).randbytes(3 * CHUNK + 1)  # 4 chunks
    chunks = [data[i:i + CHUNK] for i in range(0, len(data), CHUNK)]

    s1 = Server(data_dir, tmp_path)
    s1.wait_ready()
    try:
        with httpx.Client(timeout=30) as client:
            tid = create_task(client, s1.base, data)
            for i, c in enumerate(chunks):
                assert put_chunk(client, s1.base, tid, i, c).status_code == 200
            chunk_dir = data_dir / "chunks" / tid
            # 去掉分块目录写权限，使其中所有分块 unlink 失败（root 仍可删除，
            # 因此该用例在非 root 环境才断言中断；root 下退化为直接完成）
            import os as _os
            _os.chmod(chunk_dir, 0o500)
            r = client.post(f"{s1.base}/api/tasks/{tid}/cancel")
            body = r.json()
            is_root = _os.geteuid() == 0
            if is_root:
                assert body["state"] == "cancelled"
            else:
                assert r.status_code == 200 and body["state"] == "cancelling"
                assert body["cleanup_pending_count"] == len(chunks)
    finally:
        s1.kill()

    # 恢复权限，模拟运维修复磁盘后重启进程
    import os as _os
    chunk_dir = data_dir / "chunks" / tid
    if chunk_dir.exists():
        _os.chmod(chunk_dir, 0o700)
        for p in chunk_dir.iterdir():
            _os.chmod(p, 0o600)

    s2 = Server(data_dir, tmp_path)
    try:
        s2.wait_ready()
        with httpx.Client(timeout=30) as client:
            st = client.get(f"{s2.base}/api/tasks/{tid}").json()
            assert st["task_id"] == tid  # 任务编号保留
            if st["state"] == "cancelling":
                assert st["cleanup_pending_count"] >= 1  # 不虚报已回收
                r2 = client.post(f"{s2.base}/api/tasks/{tid}/cancel")
                assert r2.json()["state"] == "cancelled"
            assert st["state"] in ("cancelling", "cancelled")
            final_st = client.get(f"{s2.base}/api/tasks/{tid}").json()
            assert final_st["state"] == "cancelled"
            assert not (data_dir / "chunks" / tid).exists()
    finally:
        s2.stop()

