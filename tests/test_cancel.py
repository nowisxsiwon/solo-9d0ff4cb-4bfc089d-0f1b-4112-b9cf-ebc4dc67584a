"""Cancellation tests: state rules, chunk reclamation, idempotent repeat,
cleanup interruption/retry, restart recovery, and legacy-DB migration."""
import hashlib
import random
import sqlite3
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app import storage as storage_mod  # noqa: E402
from app.main import CHUNK_SIZE, create_app  # noqa: E402


def sha256(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def make_client(tmp_path: Path) -> TestClient:
    return TestClient(create_app(tmp_path / "data"))


def make_task(client: TestClient, data: bytes, sha=None) -> str:
    r = client.post(
        "/api/tasks",
        json={"filename": "pkg.bin", "size": len(data),
              "sha256": sha or sha256(data)},
    )
    assert r.status_code == 201, r.text
    return r.json()["task_id"]


def chunks_of(data: bytes):
    return [data[i : i + CHUNK_SIZE] for i in range(0, len(data), CHUNK_SIZE)]


def put(client, tid, idx, payload):
    return client.put(f"/api/tasks/{tid}/chunks/{idx}", content=payload)


def upload_all(client, tid, data):
    for i, c in enumerate(chunks_of(data)):
        r = put(client, tid, i, c)
        assert r.status_code == 200, (i, r.text)


DATA = random.Random(42).randbytes(2 * CHUNK_SIZE + 123)  # 3 chunks


def test_cancel_uploading_removes_everything(tmp_path):
    c = make_client(tmp_path)
    tid = make_task(c, DATA)
    upload_all(c, tid, DATA)
    chunk_dir = tmp_path / "data" / "chunks" / tid
    assert len(list(chunk_dir.iterdir())) == 3

    r = c.post(f"/api/tasks/{tid}/cancel")
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["state"] == "cancelled"
    assert body["cleanup_pending_count"] == 0
    assert body["cleanup_pending_chunks"] == []
    assert body["cancelled_at"]

    # 空间已回收：无分块文件、无 DB 行、无分块目录
    assert not chunk_dir.exists()
    st = c.get(f"/api/tasks/{tid}").json()
    assert st["state"] == "cancelled"
    assert st["received_count"] == 0
    assert st["cleanup_pending_count"] == 0
    with sqlite3.connect(tmp_path / "data" / "uploader.db") as raw:
        assert raw.execute(
            "SELECT COUNT(*) FROM chunks WHERE task_id=?", (tid,)
        ).fetchone()[0] == 0

    # 撤销后不可续传、不可提交发布
    assert put(c, tid, 0, chunks_of(DATA)[0]).status_code == 409
    assert c.post(f"/api/tasks/{tid}/finalize").status_code == 409
    assert c.get(f"/api/tasks/{tid}/download").status_code == 409


def test_repeated_cancel_reports_current_state(tmp_path):
    c = make_client(tmp_path)
    tid = make_task(c, DATA)
    upload_all(c, tid, DATA)
    r1 = c.post(f"/api/tasks/{tid}/cancel")
    r2 = c.post(f"/api/tasks/{tid}/cancel")
    r3 = c.post(f"/api/tasks/{tid}/cancel")
    assert all(r.status_code == 200 for r in (r1, r2, r3))
    assert all(r.json()["state"] == "cancelled" for r in (r1, r2, r3))
    # 没有任何残留
    assert not (tmp_path / "data" / "chunks" / tid).exists()


def test_cancel_partial_upload_keeps_task_id(tmp_path):
    c = make_client(tmp_path)
    tid = make_task(c, DATA)
    put(c, tid, 0, chunks_of(DATA)[0])
    r = c.post(f"/api/tasks/{tid}/cancel")
    assert r.status_code == 200 and r.json()["state"] == "cancelled"
    # 任务编号保留供核对
    assert c.get(f"/api/tasks/{tid}").json()["task_id"] == tid
    listing = c.get("/api/tasks").json()["tasks"]
    assert any(t["task_id"] == tid and t["state"] == "cancelled" for t in listing)


def test_published_and_failed_tasks_cannot_be_cancelled(tmp_path):
    c = make_client(tmp_path)
    # 已发布：拒绝撤销，成品仍可下载
    tid_pub = make_task(c, DATA)
    upload_all(c, tid_pub, DATA)
    assert c.post(f"/api/tasks/{tid_pub}/finalize").json()["state"] == "published"
    r = c.post(f"/api/tasks/{tid_pub}/cancel")
    assert r.status_code == 409
    assert c.get(f"/api/tasks/{tid_pub}").json()["state"] == "published"
    assert c.get(f"/api/tasks/{tid_pub}/download").content == DATA

    # 摘要失败（终态）：同样不可撤销
    tid_fail = make_task(c, DATA, sha=sha256(b"other"))
    upload_all(c, tid_fail, DATA)
    assert c.post(f"/api/tasks/{tid_fail}/finalize").status_code == 409
    assert c.post(f"/api/tasks/{tid_fail}/cancel").status_code == 409
    assert c.get(f"/api/tasks/{tid_fail}").json()["state"] == "failed"


def test_cancel_unknown_task_404(tmp_path):
    c = make_client(tmp_path)
    assert c.post(f"/api/tasks/{'0' * 32}/cancel").status_code == 404


def test_cleanup_interruption_shows_pending_and_can_retry(tmp_path, monkeypatch):
    c = make_client(tmp_path)
    tid = make_task(c, DATA)
    upload_all(c, tid, DATA)
    chunk_dir = tmp_path / "data" / "chunks" / tid

    real_unlink = storage_mod.unlink_chunk
    blocked = {1}  # 第 1 块删除失败

    def flaky(path):
        if Path(path).name == f"{1:08d}.part":
            raise OSError("I/O error")
        return real_unlink(path)

    monkeypatch.setattr(storage_mod, "unlink_chunk", flaky)
    r = c.post(f"/api/tasks/{tid}/cancel")
    assert r.status_code == 200
    body = r.json()
    assert body["state"] == "cancelling"          # 不虚报完成
    assert body["cleanup_pending_chunks"] == [1]
    assert body["cleanup_pending_count"] == 1
    # 其它两块已真正删除，只剩失败的一块
    assert sorted(p.name for p in chunk_dir.iterdir()) == [f"{1:08d}.part"]
    with sqlite3.connect(tmp_path / "data" / "uploader.db") as raw:
        rows = raw.execute(
            "SELECT chunk_index FROM chunks WHERE task_id=?", (tid,)
        ).fetchall()
    assert rows == [(1,)]

    # 列表也显示待清理数量，且不允许续传/提交
    item = next(t for t in c.get("/api/tasks").json()["tasks"]
                if t["task_id"] == tid)
    assert item["state"] == "cancelling" and item["cleanup_pending_count"] == 1
    assert put(c, tid, 1, chunks_of(DATA)[1]).status_code == 409
    assert c.post(f"/api/tasks/{tid}/finalize").status_code == 409

    # 恢复后重复撤销即继续清理至完成
    monkeypatch.undo()
    r2 = c.post(f"/api/tasks/{tid}/cancel")
    assert r2.status_code == 200
    assert r2.json()["state"] == "cancelled"
    assert r2.json()["cleanup_pending_count"] == 0
    assert not chunk_dir.exists()


def test_restart_during_cleanup_resumes_to_completion(tmp_path, monkeypatch):
    c1 = make_client(tmp_path)
    tid = make_task(c1, DATA)
    upload_all(c1, tid, DATA)

    def boom(path):
        raise OSError("disk unavailable")

    monkeypatch.setattr(storage_mod, "unlink_chunk", boom)
    r = c1.post(f"/api/tasks/{tid}/cancel")
    assert r.json()["state"] == "cancelling"
    monkeypatch.undo()

    # 进程重启：状态与待清理信息从 SQLite/磁盘恢复
    c2 = make_client(tmp_path)
    st = c2.get(f"/api/tasks/{tid}").json()
    assert st["state"] == "cancelling"
    assert st["cleanup_pending_chunks"] == [0, 1, 2]
    # 任务编号保留
    assert st["task_id"] == tid

    r2 = c2.post(f"/api/tasks/{tid}/cancel")
    assert r2.json()["state"] == "cancelled"
    assert not (tmp_path / "data" / "chunks" / tid).exists()
    # 重启后仍不可续传/提交
    assert put(c2, tid, 0, chunks_of(DATA)[0]).status_code == 409
    assert c2.post(f"/api/tasks/{tid}/finalize").status_code == 409


def test_orphan_db_row_without_file_is_reported_and_cleaned(tmp_path):
    c = make_client(tmp_path)
    tid = make_task(c, DATA)
    upload_all(c, tid, DATA)
    # 手工置为 cancelling 并制造“有 DB 行、无文件”的崩溃残留
    raw_path = tmp_path / "data" / "uploader.db"
    with sqlite3.connect(raw_path) as raw:
        raw.execute("UPDATE tasks SET state='cancelling' WHERE id=?", (tid,))
        (tmp_path / "data" / "chunks" / tid / f"{1:08d}.part").unlink()
    st = c.get(f"/api/tasks/{tid}").json()
    assert st["cleanup_pending_chunks"] == [0, 1, 2]  # 1 仍被如实计入
    r = c.post(f"/api/tasks/{tid}/cancel")
    assert r.json()["state"] == "cancelled"
    with sqlite3.connect(raw_path) as raw:
        assert raw.execute(
            "SELECT COUNT(*) FROM chunks WHERE task_id=?", (tid,)
        ).fetchone()[0] == 0


def test_legacy_database_migrates_and_supports_cancel(tmp_path):
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True)
    db_path = data_dir / "uploader.db"
    # 旧版 schema（仅三种状态、无 cancelled_at）
    with sqlite3.connect(db_path) as raw:
        raw.executescript(
            """
            CREATE TABLE tasks (
                id TEXT PRIMARY KEY, filename TEXT NOT NULL, size INTEGER NOT NULL,
                sha256 TEXT NOT NULL, chunk_size INTEGER NOT NULL,
                total_chunks INTEGER NOT NULL,
                state TEXT NOT NULL DEFAULT 'uploading'
                  CHECK (state IN ('uploading', 'published', 'failed')),
                created_at TEXT NOT NULL, published_at TEXT);
            CREATE TABLE chunks (
                task_id TEXT NOT NULL REFERENCES tasks(id),
                chunk_index INTEGER NOT NULL, sha256 TEXT NOT NULL,
                size INTEGER NOT NULL, PRIMARY KEY (task_id, chunk_index));
            """
        )
        raw.execute(
            "INSERT INTO tasks VALUES ('abc','p.bin',1,'x',1,1,'uploading','t0',NULL)"
        )

    c = make_client(tmp_path)  # 触发迁移
    st = c.get("/api/tasks/abc").json()
    assert st["state"] == "uploading" and "cancelled_at" in st
    # 新状态可写入
    with sqlite3.connect(db_path) as raw:
        raw.execute(
            "UPDATE tasks SET state='cancelling', cancelled_at='t1' WHERE id='abc'"
        )
    r = c.post("/api/tasks/abc/cancel")
    assert r.status_code == 200 and r.json()["state"] == "cancelled"
    # 旧任务数据未丢失
    assert c.get("/api/tasks/abc").json()["filename"] == "p.bin"


def test_cancel_empty_file_task(tmp_path):
    c = make_client(tmp_path)
    tid = make_task(c, b"")
    r = c.post(f"/api/tasks/{tid}/cancel")
    assert r.status_code == 200 and r.json()["state"] == "cancelled"
    assert r.json()["cleanup_pending_count"] == 0
