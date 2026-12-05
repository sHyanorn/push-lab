"""Download sources with their expected sizes and checksums."""

from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class Source:
    dataset: str
    url: str
    filename: str
    size: int
    algorithm: Literal["md5", "sha256"]
    checksum: str


KUAIRAND_PURE = Source(
    dataset="kuairand",
    url="https://zenodo.org/api/records/10439422/files/KuaiRand-Pure.tar.gz/content",
    filename="KuaiRand-Pure.tar.gz",
    size=47_432_272,
    # Published by Zenodo for record 10439422
    algorithm="md5",
    checksum="0820331067a3784d9691136f772b35a7",
)

HILLSTROM = Source(
    dataset="hillstrom",
    # The host serves no valid certificate for HTTPS; integrity rests on the checksum (D015)
    url=(
        "http://www.minethatdata.com/"
        "Kevin_Hillstrom_MineThatData_E-MailAnalytics_DataMiningChallenge_2008.03.20.csv"
    ),
    filename="hillstrom.csv",
    size=3_964_977,
    # Computed on 2026-11-08; the source publishes no checksum
    algorithm="sha256",
    checksum="0e5893329d8b93cefecc571777672028290ab69865718020c78c7284f291aece",
)

CRITEO_UPLIFT = Source(
    dataset="criteo",
    url=(
        "https://huggingface.co/datasets/criteo/criteo-uplift/resolve/main/"
        "criteo-research-uplift-v2.1.csv.gz"
    ),
    filename="criteo-research-uplift-v2.1.csv.gz",
    size=311_422_618,
    # Git LFS object id published by Hugging Face
    algorithm="sha256",
    checksum="2716e1bf0fd157a93b5bf86924d9088419dfbac2022c6cd90030220634f616dc",
)

# Small sample shipped in the Open Bandit Pipeline repository, pinned to one commit
OBD_COMMIT = "8cbd5fa4558b7ad2ba4781546d6604e4cc3e07c4"
_OBD_BASE = f"https://raw.githubusercontent.com/st-tech/zr-obp/{OBD_COMMIT}/obd"


def _obd(policy: str, kind: str, size: int, sha256: str) -> Source:
    remote = "men.csv" if kind == "log" else "item_context.csv"
    local = f"{policy}_men.csv" if kind == "log" else f"{policy}_men_item_context.csv"
    return Source(
        dataset="obd",
        url=f"{_OBD_BASE}/{policy}/men/{remote}",
        filename=local,
        size=size,
        # Computed on 2026-11-08 from the pinned commit
        algorithm="sha256",
        checksum=sha256,
    )


OBD_MEN = (
    _obd(
        "random",
        "log",
        3_336_811,
        "ede6d08c6877f99cd3770f7d09e26c738e6aa6de4445ccccfb1356ba5d06b1eb",
    ),
    _obd(
        "random", "items", 4_287, "6d855c2b7e917d0448d71bbe62c023147495882c0fdc8c41e86fef86abf9fe09"
    ),
    _obd(
        "bts", "log", 3_240_432, "db6d1f7ed2d591ba521533e45286d4c1fba7fe57a8ad2e80342210335f43c527"
    ),
    _obd("bts", "items", 4_287, "3b411ed6b0471316321a6b93f4f756bb25888eac6218cd71d0b603d41d85732d"),
)

# Full dataset, used only for the Men's campaign (METHODS 14.2); optional, never in CI
OBD_FULL = Source(
    dataset="obd_full",
    url="https://research.zozo.com/data_release/open_bandit_dataset.zip",
    filename="open_bandit_dataset.zip",
    size=412_931_917,
    # No published checksum; computed on 2026-11-08 at download
    algorithm="sha256",
    checksum="e8ec18196582a5937381a1776382ca940689b90a18d2dcd1fb635be6df614d78",
)

# Duolingo notification logs (METHODS 15, D067): Harvard Dataverse doi:10.7910/DVN/23ZWVI,
# version 1.0, with the sizes and MD5 checksums Dataverse publishes; optional, never in CI
_DATAVERSE = "https://dataverse.harvard.edu/api/access/datafile"


def _duolingo(filename: str, file_id: int, size: int, md5: str) -> Source:
    return Source("duolingo", f"{_DATAVERSE}/{file_id}", filename, size, "md5", md5)


DUOLINGO = (
    _duolingo("train-part-1.tar.gz", 3869914, 1_451_216_512, "2caf882c2ab597eaa78aa41175107b4d"),
    _duolingo("train-part-2.tar.gz", 3869916, 1_443_417_763, "1076d32152e4e7a9e04fa2a1a7a6c781"),
    _duolingo("train-part-3.tar.gz", 3869920, 1_136_152_293, "0d090c0f66a7c1e4f5b506ea38ac81f3"),
    _duolingo("test-part-1.tar.gz", 3869919, 1_813_336_059, "3a7f557ebe04f07ec1c851d90ec6acc1"),
    _duolingo("test-part-2.tar.gz", 3869918, 1_729_355_452, "63ea098c327404f52781ea46659babbc"),
    _duolingo("test-part-3.tar.gz", 3869915, 1_775_437_213, "26cb1808ed94c358f3224a4fb3566cc8"),
    # The dataset's readme, with the column descriptions (D070)
    _duolingo("readme.md", 3869925, 3_322, "5bbb0eccd2afe0fe148fb1beb9b7027b"),
)

# The pilot of METHODS 16.2 fetches the training archives and the readme only (D083)
DUOLINGO_TRAIN_ONLY = tuple(s for s in DUOLINGO if not s.filename.startswith("test-"))

SOURCES: dict[str, tuple[Source, ...]] = {
    "kuairand": (KUAIRAND_PURE,),
    "hillstrom": (HILLSTROM,),
    "criteo": (CRITEO_UPLIFT,),
    "obd": OBD_MEN,
}
# Fetched only when named with --only
OPTIONAL: dict[str, tuple[Source, ...]] = {"obd_full": (OBD_FULL,), "duolingo": DUOLINGO}
