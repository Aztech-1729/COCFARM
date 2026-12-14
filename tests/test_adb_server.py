"""Shell commands and screenshots spoken straight to the adb server (no adb.exe)."""

import socket
import struct
import threading

import pytest

from farmbot import device
from farmbot.device import AdbDevice, DeviceError


class FakeServer:
    """An adb server on a free port: answers each connection with ``reply(service)``."""

    def __init__(self, reply):
        self.reply = reply
        self.services = []
        self.sock = socket.socket()
        self.sock.bind(("127.0.0.1", 0))
        self.sock.listen()
        self.port = self.sock.getsockname()[1]
        threading.Thread(target=self._serve, daemon=True).start()

    def _serve(self):
        while True:
            try:
                conn, _ = self.sock.accept()
            except OSError:
                return
            with conn:
                while True:
                    size = conn.recv(4)
                    if not size:
                        break
                    service = conn.recv(int(size, 16)).decode()
                    self.services.append(service)
                    if service.startswith("host:transport:"):
                        if service.endswith("missing"):
                            msg = b"device 'missing' not found"
                            conn.sendall(b"FAIL" + f"{len(msg):04x}".encode() + msg)
                            break
                        conn.sendall(b"OKAY")
                        continue
                    if service.endswith(":features"):
                        text = self.features.encode()
                        conn.sendall(b"OKAY" + f"{len(text):04x}".encode() + text)
                        break
                    conn.sendall(b"OKAY" + self.reply(service))
                    break

    features = "shell_v2,cmd"


def v2(out=b"", err=b"", code=0):
    data = b""
    if out:
        data += bytes([1]) + struct.pack("<I", len(out)) + out
    if err:
        data += bytes([2]) + struct.pack("<I", len(err)) + err
    return data + bytes([3]) + struct.pack("<I", 1) + bytes([code])


def make(server, serial="127.0.0.1:5555"):
    d = AdbDevice(serial, "adb", server_port=server.port)
    d._direct = True  # (a stand-in runner turns it off)
    d._run = lambda cmd: pytest.fail(f"adb.exe was run: {cmd}")
    return d


def test_shell_goes_through_the_server_with_its_exit_code():
    server = FakeServer(lambda s: v2(b"hi\n") if "echo" in s else v2(err=b"No such file", code=1))
    d = make(server)
    assert d.shell("echo", "hi") == "hi\n"
    assert "shell,v2,raw:echo hi" in server.services
    with pytest.raises(DeviceError, match=r"adb failed \(1\): No such file"):
        d.shell("ls", "/nope")


def test_screenshots_come_raw_through_the_server():
    w, h = 4, 2
    raw = struct.pack("<III", w, h, 1) + bytes(w * h * 4)
    server = FakeServer(lambda s: raw)
    image = make(server).screenshot()
    assert image.shape == (h, w, 3)
    assert "exec:screencap" in server.services


def test_old_android_without_shell_v2_gets_the_plain_shell():
    server = FakeServer(lambda s: b"plain\n")
    server.features = "cmd"
    assert make(server).shell("echo", "plain") == "plain\n"
    assert "shell:echo plain" in server.services


def test_a_device_the_server_doesnt_know_reconnects_like_adb_exe():
    server = FakeServer(lambda s: v2(b"ok"))
    d = make(server, "missing")
    reconnected = []
    d.connect = lambda afresh=False: reconnected.append(afresh)
    with pytest.raises(DeviceError, match="not found"):
        d.shell("echo")
    assert reconnected  # tried once more after reconnecting, as with adb.exe


def test_no_server_yet_falls_back_to_adb_exe():
    free = socket.socket()
    free.bind(("127.0.0.1", 0))
    port = free.getsockname()[1]
    free.close()  # nothing listens there
    ran = []
    d = AdbDevice("127.0.0.1:5555", "adb", server_port=port)
    d._direct = True
    d._run = lambda cmd: ran.append(cmd) or b"1\n"
    assert d.shell("getprop", "sys.boot_completed") == "1\n"
    assert ran and ran[0][-3:] == ["shell", "getprop", "sys.boot_completed"]


def test_a_stand_in_runner_is_always_used():
    d = AdbDevice("127.0.0.1:5555", "adb", runner=lambda cmd: b"x", server_port=1)
    assert not d._direct and d.shell("echo") == "x"


class SyncServer:
    """An adb server taking one push (sync: SEND, DATA..., DONE)."""

    def __init__(self, fail=b""):
        self.fail = fail
        self.files = {}
        self.sock = socket.socket()
        self.sock.bind(("127.0.0.1", 0))
        self.sock.listen()
        self.port = self.sock.getsockname()[1]
        threading.Thread(target=self._serve, daemon=True).start()

    def _read(self, conn, n):
        data = b""
        while len(data) < n:
            data += conn.recv(n - len(data))
        return data

    def _serve(self):
        conn, _ = self.sock.accept()
        with conn:
            for _ in range(2):  # host:transport, sync:
                self._read(conn, int(self._read(conn, 4), 16))
                conn.sendall(b"OKAY")
            kind, size = self._read(conn, 4), struct.unpack("<I", self._read(conn, 4))[0]
            assert kind == b"SEND"
            path = self._read(conn, size).decode().rsplit(",", 1)[0]
            data = b""
            while True:
                kind, size = self._read(conn, 4), struct.unpack("<I", self._read(conn, 4))[0]
                if kind == b"DONE":
                    break
                assert kind == b"DATA" and size <= device.SYNC_CHUNK
                data += self._read(conn, size)
            if self.fail:
                conn.sendall(b"FAIL" + struct.pack("<I", len(self.fail)) + self.fail)
                return
            self.files[path] = data
            conn.sendall(b"OKAY" + struct.pack("<I", 0))


def test_files_are_pushed_through_the_server_in_chunks():
    server = SyncServer()
    data = bytes(range(256)) * 1000  # several DATA packets
    make(server).push_bytes(data, "/data/local/tmp/farmbot_taps")
    assert server.files == {"/data/local/tmp/farmbot_taps": data}


def test_a_refused_push_says_why():
    server = SyncServer(fail=b"Permission denied")
    with pytest.raises(DeviceError, match="Permission denied"):
        make(server).push_bytes(b"x", "/system/nope")


def test_a_push_with_no_server_uses_adb_exe():
    free = socket.socket()
    free.bind(("127.0.0.1", 0))
    port = free.getsockname()[1]
    free.close()
    ran = []
    d = AdbDevice("127.0.0.1:5555", "adb", server_port=port)
    d._direct = True
    d._run = lambda cmd: ran.append(cmd) or b""
    d.push_bytes(b"abc", "/data/local/tmp/f")
    assert ran[0][-3] == "push" and ran[0][-1] == "/data/local/tmp/f"


def test_an_answer_claiming_more_than_any_adb_answer_is_refused_unread():
    from farmbot import adb_server

    class Silent:
        def recv(self, n):
            raise AssertionError("nothing is read (or allocated) on the peer's word")

    with pytest.raises(DeviceError, match="claimed"):
        adb_server._read_exact(Silent(), adb_server.MAX_READ + 1)
