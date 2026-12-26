"""Child-only HTTP evidence recorder. Install before entering the external CLI."""
import io
import json
import os
from pathlib import Path
import runpy
import sys
import time
import urllib.request


def write_all(file, data):
    remaining = memoryview(data)
    while remaining:
        n = file.write(remaining)
        if not n:
            raise OSError("incomplete evidence write")
        remaining = remaining[n:]


class RecordedResponse:
    def __init__(self, response, path):
        self.response = response
        self.file = path.open("xb", buffering=0)
        self.reader = response
        # The HTTP error handler may close the response without reading the body.
        if response.status >= 300:
            try:
                self.reader = io.BytesIO(self.read())
            finally:
                self.file.close()

    def __getattr__(self, key):
        return getattr(self.response, key)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        try:
            # The pinned clients stop at [DONE] before its trailing separator.
            if not self.file.closed:
                while self.read(65536):
                    pass
        finally:
            self.file.close()
            self.response.close()

    def __iter__(self):
        return self

    def record(self, data):
        if not self.file.closed:
            write_all(self.file, data)
        return data

    def __next__(self):
        return self.capture(next, self.reader)

    def read(self, *args, **kwargs):
        return self.capture(self.reader.read, *args, **kwargs)

    def capture(self, operation, *args, **kwargs):
        try:
            return self.record(operation(*args, **kwargs))
        except Exception as exc:
            partial = getattr(exc, "partial", None)
            if isinstance(partial, bytes):
                self.record(partial)
            raise


class Observe(urllib.request.HTTPRedirectHandler):
    def __init__(self, base, directory):
        self.base = base
        self.directory = directory

    def redirect_request(self, *args):
        raise ValueError("redirect")

    def http_request(self, req):
        if not req.full_url.startswith(self.base + "/") or req.has_header("Authorization"):
            raise ValueError("expected unauthenticated loopback traffic")
        folder = self.directory / f"{time.monotonic_ns():020d}-{os.getpid()}"
        folder.mkdir()
        req.capture = folder
        (folder / "request.bin").write_bytes(req.data or b"")
        (folder / "request.json").write_text(json.dumps(dict(
            method=req.get_method(), url=req.full_url, headers=req.header_items())))
        return req

    def http_response(self, req, response):
        (req.capture / "response.json").write_text(json.dumps(dict(
            status=response.status, headers=list(response.headers.items()))))
        return RecordedResponse(response, req.capture / "response.bin")

    def https_request(self, req):
        raise ValueError("unexpected HTTPS endpoint")


if __name__ == "__main__":
    folder = Path(os.environ["SPARKPLUG_CAPTURE"])
    hook = Observe(os.environ["SPARKPLUG_ENDPOINT"], folder)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), hook)
    urllib.request.install_opener(opener)
    role, script = sys.argv[1:3]
    if (role not in ("client", "quality") or script != os.environ["SPARKPLUG_"+role.upper()]
            or urllib.request._opener is not opener or hook not in opener.handlers):
        raise RuntimeError("recorder unavailable")
    with (folder.parent / (role+".ready")).open("x") as marker:
        marker.write(script)
    sys.argv = sys.argv[2:]
    sys.path.insert(0, str(Path(script).parent))
    runpy.run_path(script, run_name="__main__")
