"""Download the output of every saved version of our Kaggle model notebooks.

The Kaggle CLI only fetches the *latest* version's output, but the v1 API can
address any version:

    GET /api/v1/kernels/output/download/{owner}/{slug}?version_number=V

which redirects to a zip of that version's whole output directory. We keep only
the inference-server dump records (run.json + one JSON per /generate call) and
drop the rest (cloned repo, logs, accuracy zips).

Auth comes from ~/.kaggle/kaggle.json (the usual API token). Versions whose run
failed or produced no dumps are recorded in <outdir>/manifest.json and skipped.
Requires: pip install kaggle requests
"""

import argparse
import io
import json
import zipfile
from pathlib import Path

import requests
from kagglesdk import KaggleClient
from kagglesdk.kernels.types.kernels_api_service import ApiGetKernelRequest

OWNER = "your-kaggle-username"
KERNELS = [
    "qwen-2-5-coder-32b-instruct-int4",
    "qwen-2-5-coder-7b-instruct-int8",
    "qwen-2-5-coder-7b-instruct-int4",
    "qwen2-5-coder-7b-instruct",
]
KEEP = "/inference_server/dumps/"  # what to extract from each output zip


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-o", "--outdir", type=Path, default=Path("kaggle_outputs"))
    args = parser.parse_args()
    out = args.outdir

    creds = json.load(open(Path.home() / ".kaggle/kaggle.json"))
    auth = (creds["username"], creds["key"])
    manifest = {}

    with KaggleClient() as client:
        for slug in KERNELS:
            req = ApiGetKernelRequest()
            req.user_name = OWNER
            req.kernel_slug = slug
            kernel = client.kernels.kernels_api_client.get_kernel(req)
            n_versions = kernel.metadata.current_version_number
            print(f"{slug}: {n_versions} versions", flush=True)
            manifest[slug] = {"versions": n_versions, "downloaded": [],
                              "empty": [], "failed": []}

            for v in range(1, n_versions + 1):
                dest = out / slug / f"v{v:03d}"
                if dest.exists():
                    manifest[slug]["downloaded"].append(v)
                    print(f"  v{v}: already present", flush=True)
                    continue
                url = ("https://www.kaggle.com/api/v1/kernels/output/download/"
                       f"{OWNER}/{slug}")
                try:
                    r = requests.get(url, params={"version_number": v},
                                     auth=auth, timeout=600)
                    if not r.ok:
                        manifest[slug]["failed"].append(
                            {"version": v, "status": r.status_code})
                        print(f"  v{v}: HTTP {r.status_code}", flush=True)
                        continue
                    zf = zipfile.ZipFile(io.BytesIO(r.content))
                    members = [n for n in zf.namelist() if KEEP in n]
                    if not members:
                        manifest[slug]["empty"].append(v)
                        print(f"  v{v}: no dump files in output", flush=True)
                        continue
                    dest.mkdir(parents=True, exist_ok=True)
                    for name in members:
                        rel = name.split(KEEP, 1)[1]
                        target = dest / rel
                        target.parent.mkdir(parents=True, exist_ok=True)
                        target.write_bytes(zf.read(name))
                    manifest[slug]["downloaded"].append(v)
                    print(f"  v{v}: ok ({len(members)} dump files)", flush=True)
                except Exception as e:
                    manifest[slug]["failed"].append(
                        {"version": v, "error": str(e)[:200]})
                    print(f"  v{v}: ERROR {str(e)[:120]}", flush=True)

    out.mkdir(parents=True, exist_ok=True)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print("done")


if __name__ == "__main__":
    main()
