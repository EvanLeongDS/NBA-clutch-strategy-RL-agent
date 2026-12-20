"""Copy the local raw cache (bronze) and processed parquet (silver) to Azure Blob.

Authenticates with DefaultAzureCredential, i.e. your `az login` session locally
or a managed identity in Azure. No storage keys in code or config.
"""

from __future__ import annotations

import logging
from pathlib import Path

from tqdm import tqdm

from clutch import config

log = logging.getLogger(__name__)


def _container_client():
    try:
        from azure.identity import DefaultAzureCredential
        from azure.storage.blob import BlobServiceClient
    except ImportError as exc:
        raise SystemExit('Install the Azure extras first: pip install -e ".[azure]"') from exc
    if not config.AZURE_STORAGE_ACCOUNT:
        raise SystemExit("Set AZURE_STORAGE_ACCOUNT in .env (see infra/README.md).")
    url = f"https://{config.AZURE_STORAGE_ACCOUNT}.blob.core.windows.net"
    svc = BlobServiceClient(url, credential=DefaultAzureCredential())
    return svc.get_container_client(config.AZURE_STORAGE_CONTAINER)


def _upload_tree(container, root: Path, prefix: str) -> int:
    existing = {b.name for b in container.list_blobs(name_starts_with=prefix)}
    files = [p for p in root.rglob("*") if p.is_file() and not p.name.endswith(".tmp")]
    todo = [(p, f"{prefix}{p.relative_to(root).as_posix()}") for p in files]
    todo = [(p, name) for p, name in todo if name not in existing]
    for path, name in tqdm(todo, desc=f"upload {prefix}", unit="file"):
        with open(path, "rb") as f:
            container.upload_blob(name, f, overwrite=True)
    return len(todo)


def upload_raw() -> None:
    container = _container_client()
    n_raw = _upload_tree(container, config.RAW_DIR, "nba_api/")
    n_proc = 0
    if config.PROCESSED_DIR.exists():
        # processed files change on every re-parse, so always overwrite them
        for p in config.PROCESSED_DIR.glob("*.parquet"):
            with open(p, "rb") as f:
                container.upload_blob(f"processed/{p.name}", f, overwrite=True)
            n_proc += 1
    log.info("uploaded %d new raw files and %d processed files", n_raw, n_proc)
