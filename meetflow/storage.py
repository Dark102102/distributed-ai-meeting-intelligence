"""Object storage abstraction: a local directory (development) or Google Cloud Storage."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from abc import ABC, abstractmethod
from pathlib import Path, PurePosixPath
from typing import Any

from meetflow.config import get_settings


def validate_key(key: str) -> str:
    path = PurePosixPath(key)
    if not key or key.endswith("/") or path.is_absolute() or ".." in path.parts:
        raise ValueError(f"invalid storage key: {key!r}")
    return str(path)


class Storage(ABC):
    @abstractmethod
    def put_bytes(self, key: str, data: bytes, content_type: str = "application/octet-stream") -> str:
        """Store bytes under key and return the object's URI."""

    @abstractmethod
    def get_bytes(self, key: str) -> bytes: ...

    @abstractmethod
    def upload_file(self, local_path: str | Path, key: str, content_type: str = "application/octet-stream") -> str: ...

    @abstractmethod
    def download_file(self, key: str, local_path: str | Path) -> Path: ...

    @abstractmethod
    def exists(self, key: str) -> bool: ...

    @abstractmethod
    def uri(self, key: str) -> str: ...

    @abstractmethod
    def healthcheck(self) -> None:
        """Raise if the store is unreachable."""

    def put_json(self, key: str, obj: Any) -> str:
        return self.put_bytes(key, json.dumps(obj, indent=2, default=str).encode("utf-8"), "application/json")

    def get_json(self, key: str) -> Any:
        return json.loads(self.get_bytes(key))


class LocalStorage(Storage):
    """Files under a root directory. In Docker this is a volume shared by the API and workers.

    Writes go to a temp file and are renamed into place, so a reader never sees a partial object.
    """

    def __init__(self, root: str | Path):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def _path(self, key: str) -> Path:
        return self.root / validate_key(key)

    def _atomic_write(self, dest: Path, write) -> None:
        dest.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=dest.parent, prefix=".tmp-")
        try:
            with os.fdopen(fd, "wb") as handle:
                write(handle)
            os.replace(tmp, dest)
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise

    def put_bytes(self, key, data, content_type="application/octet-stream"):
        self._atomic_write(self._path(key), lambda handle: handle.write(data))
        return self.uri(key)

    def get_bytes(self, key):
        try:
            return self._path(key).read_bytes()
        except FileNotFoundError:
            raise FileNotFoundError(f"storage object not found: {key}") from None

    def upload_file(self, local_path, key, content_type="application/octet-stream"):
        with open(local_path, "rb") as src:
            self._atomic_write(self._path(key), lambda handle: shutil.copyfileobj(src, handle))
        return self.uri(key)

    def download_file(self, key, local_path):
        local_path = Path(local_path)
        local_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            shutil.copyfile(self._path(key), local_path)
        except FileNotFoundError:
            raise FileNotFoundError(f"storage object not found: {key}") from None
        return local_path

    def exists(self, key):
        return self._path(key).exists()

    def uri(self, key):
        return self._path(key).as_uri()

    def healthcheck(self):
        if not self.root.is_dir() or not os.access(self.root, os.W_OK):
            raise OSError(f"storage directory {self.root} is not writable")


class GCSStorage(Storage):
    """Google Cloud Storage. On a GCE VM, credentials come from the VM's service account."""

    def __init__(self, bucket_name: str):
        from google.cloud import storage as gcs

        self.bucket_name = bucket_name
        self._client = gcs.Client()
        self._bucket = self._client.bucket(bucket_name)

    def _blob(self, key: str):
        return self._bucket.blob(validate_key(key))

    def put_bytes(self, key, data, content_type="application/octet-stream"):
        self._blob(key).upload_from_string(data, content_type=content_type)
        return self.uri(key)

    def get_bytes(self, key):
        from google.api_core.exceptions import NotFound

        try:
            return self._blob(key).download_as_bytes()
        except NotFound:
            raise FileNotFoundError(f"storage object not found: {key}") from None

    def upload_file(self, local_path, key, content_type="application/octet-stream"):
        self._blob(key).upload_from_filename(str(local_path), content_type=content_type)
        return self.uri(key)

    def download_file(self, key, local_path):
        from google.api_core.exceptions import NotFound

        local_path = Path(local_path)
        local_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            self._blob(key).download_to_filename(str(local_path))
        except NotFound:
            raise FileNotFoundError(f"storage object not found: {key}") from None
        return local_path

    def exists(self, key):
        return self._blob(key).exists()

    def uri(self, key):
        return f"gs://{self.bucket_name}/{key}"

    def healthcheck(self):
        self._blob(".health/probe").exists()  # a cheap authenticated metadata request


_storage: Storage | None = None


def get_storage() -> Storage:
    global _storage
    if _storage is None:
        settings = get_settings()
        if settings.storage_backend == "gcs":
            if not settings.gcs_bucket:
                raise RuntimeError("GCS_BUCKET must be set when STORAGE_BACKEND=gcs")
            _storage = GCSStorage(settings.gcs_bucket)
        else:
            _storage = LocalStorage(settings.local_storage_dir)
    return _storage


def reset_storage() -> None:
    global _storage
    _storage = None
