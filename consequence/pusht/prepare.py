"""Fetch and verify the 30 public rollout archives, one shard at a time."""

from __future__ import annotations

import argparse
from hashlib import file_digest
from pathlib import Path
import tarfile
from tempfile import TemporaryDirectory

from .release import DATA_REVISION, EPISODES_PER_SHARD, RELEASE_ID, RELEASE_MANIFEST, PushTRelease


# SHA-256 digests in release shard order, pinned at DATA_REVISION.
ARCHIVES = (
    "270a932b0cb42f86b361b0cf10210d48beca5e391037eafaf127d2b8ab438e07",
    "ddf2e78271056bc96c8d029443e896d09c49f58a632dc3e286539ff0649903d7",
    "5a24919789a7de7e62286eae4c45ff4c795dd71f9912e4fb2aed423ea6de65d4",
    "8c1ff73ba59fefc7cb8fd932d48bc8a67b4c9cc6dbcaf700f63832f090b69086",
    "3f3ef452fbe1060852f131b220b6ef62da3f99437cd77f25c520333bb8163e33",
    "a20a8c9af1f26d536fc52bab8d7971ef5c3ab22534c47bd988375523e1d49554",
    "ca0e017c9fa5d823e14f8f79fa150d6f660a89d84cd19f22dab7760c6bc37961",
    "3538322cba2dae8f3f470054843ca5bac56d7f7ece2b34a72ad6184b9ff3b478",
    "023a45ed456a6b9593ff66cbd2b8ecbcd5a7ef5bb3c5c6fdad3d84a9d04051a6",
    "c776caacb4d08452cb5fc373ed96f83900b54ec35f44be38488c7bbc3e310b4e",
    "8155c8017f26b0a9f62177268267d6ab06f0309c160091800dfb69e33020e4f2",
    "3c03b44f52a449fbdd6a77bd051ccc00ece537a61c264dc3c8fbb1e41b80c0b8",
    "1d0f498105f0946a75c1533f60974eaca3616f1dc34dd9998efb0eb1d94127a6",
    "ae3627677e8c084ecc9902cbf4a8df5a089a433e69a8ab71dde72f094325136e",
    "34d421c9e32f50f96d55c619c64163c51c69a19ef3a6f29b5a3af3bc30482ec1",
    "fd654bca1039665a8b4d8397bc3aef92d5aac1a7566d98777e7cc32ce01bcc06",
    "6eea5de0a9916c42c9877b66e4743f840b136ffa0274d62976f375c93e2c72f2",
    "8c3d71a4d56c0740b41ef823cbf021a2ddbd9752f893637723225a9bc1330a32",
    "48081014491a7b5ad2637edcbe7368aa42c555d19886ca3983cc59b4a7fcca02",
    "031310ad324eac9fda7cde1dba1ea6cf8c7556f67f466228db208223d1092665",
    "5ab6815af1e4b5edf6aca365760c540917f6e2da99b07b911cb80853f991dca3",
    "eae788796950f629f27e2d7d2b83f899a621b84022229c8585c2554151dd6ebc",
    "4783fcaddd7fccf453115c37f9ce1cbe53baf8fd274af1266e88f948c9b541d7",
    "b98cc0c74c301d14709d3fbb9d35e61d7d7c6abdb6e61f66437c2fbafc0a2a2c",
    "45943cad4503d5ce93c7ff7e6d8cf0ba21be4d01bf7aeca9badfb755f7312aa3",
    "4e3d262cf6cc539fa5bbc33f177995497e212f11c6566ec60e7095d82103ddd8",
    "c1451cb78b5c467113940e44e33d423e545487f68fdcc3734e36526da9f5e01d",
    "272792def29dcd007200084a19c997449c1e14c10756fd3a6dfebe579f6db38b",
    "eca22fb14616d26fb926ba770f8abecdb908d8cb2ecff6a0162dc96fef69db8b",
    "7344bbee020a7e78b3da963e0cc0c09a7266c1bb0a01e6e038ad37eb57033f55",
)


def _download(name, root):
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(repo_id=RELEASE_ID, filename=name, repo_type="dataset",
                                revision=DATA_REVISION, local_dir=root))


def _unpack(archive, target, digest):
    with archive.open("rb") as handle:
        if file_digest(handle, "sha256").hexdigest() != digest:
            raise ValueError(f"Unexpected archive contents for {target.name}")
    with TemporaryDirectory(dir=target.parent) as staging:
        with tarfile.open(archive) as source:
            source.extractall(staging, filter="data")
        candidate = Path(staging) / target.name
        if not (candidate / ".zgroup").is_file():
            raise ValueError(f"Missing Zarr group for {target.name}")
        candidate.rename(target)


def prepare(root):
    root.mkdir(parents=True, exist_ok=True)
    manifest = root / RELEASE_MANIFEST
    if not manifest.exists():
        _download(RELEASE_MANIFEST, root)
    release = PushTRelease(manifest)
    for shard, digest in zip(release.shards, ARCHIVES, strict=True):
        target = manifest.parent / shard.path
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=root) as staging:
                archive = _download(f"tar/pusht/rollouts/shard_{shard.index:02d}.tar", staging)
                _unpack(archive, target, digest)
        release._shard(release.episode_ref(shard.index * EPISODES_PER_SHARD))
        print(f"{shard.index+1:02d}/{len(ARCHIVES)}  {target}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, nargs="?", default=Path("data"))
    prepare(parser.parse_args().root)
