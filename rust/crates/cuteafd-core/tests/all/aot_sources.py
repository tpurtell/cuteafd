"""Generate real recorder observations for the Rust replay test."""

import json
import os
from pathlib import Path
import runpy
import shutil
import tempfile

generator = runpy.run_path("scripts/build/aot-source-hashes.py")
cache = generator["cache"]
runtime = runpy.run_path("scripts/build/sparkinfer-runtime.py")

with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    os.environ["HOME"] = tmp
    bundle = root / "third_party/sparkinfer"
    runtime["stage"](runtime["SOURCE"], bundle, runtime["MANIFEST"].read_text().splitlines())
    generator["verifier"].verify(bundle, runtime["LOCK"], runtime=True)
    driver = Path("python/tools/aot/check_native_rdma_build.py")
    directory = root / driver.parent
    directory.mkdir(parents=True)
    shutil.copyfile(driver, root / driver)
    for name in ("pkg", "pkg.py", "pkg_extra.py", "pkg.🐍.so", "pkg.pyc", "pkg.egg-info"):
        (directory / name).touch()
    roots = cache.Roots(root)
    keys = [
        "file|src:third_party/sparkinfer/LICENSE",
        "file|src:python/missing",
        "stat|src:python/missing",
        "stat|src:python",
        f"stat|src:{driver}",
        "list|src:python/tools/aot",
        "dist|src:python/tools/aot",
        "import|src:python/tools/aot|pkg",
        "import|src:python/tools/aot|absent",
        "import|src:python/missing|pkg",
        f"pydef|src:{driver}|repo_root",
        f"pydef|src:{driver}|MISSING_IBVERBS_MESSAGE",
        "env|PATH",
        "env|CUTEAFD_AOT_SOURCE_TEST_UNSET",
        "file-user-magic|",
    ]
    checks = {key: cache.evaluate(roots, key) for key in keys}
    index = generator["source_hashes"](root)
    with (root / driver).open("a") as out:
        out.write("\nUNRELATED = 1\n")
    print(json.dumps([index, checks, generator["source_hashes"](root)]))
