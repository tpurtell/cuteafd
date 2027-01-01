"""Generate real recorder observations for the Rust replay test."""

from importlib.machinery import PathFinder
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
    lock = root / "third_party/sparkinfer.lock.json"
    shutil.copyfile(runtime["LOCK"], lock)
    generator["verifier"].verify(bundle, lock, runtime=True)
    # Mirror Dockerfile.release's shared-input staging, independently of
    # the generator's coverage, and execute the real exporter layout policy.
    shared = json.loads(Path("scripts/build/spark-package-ranges.json").read_text())["shared_inputs"]
    for name in [*shared, "scripts/build/kernel-records.py"]:
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(name, root / name)
    driver = Path("python/tools/aot/check_native_rdma_build.py")
    directory = root / driver.parent
    directory.mkdir(parents=True)
    shutil.copyfile(driver, root / driver)
    for name in ("pkg", "pkg.py", "pkg_extra.py", "pkg.🐍.so", "pkg.pyc", "pkg.egg-info"):
        (directory / name).touch()
    roots = cache.Roots(root)
    recorder = cache.Recorder(roots).install()
    with recorder.scope(closing=lambda scope: None) as program:
        packages = generator["load_module"]("spark_packages", root / "python/tools/lib/spark_packages.py")
        packages._load_entries()
        policy = packages.layout_policy()
        policy.layouts()
        policy.default_prefill_unit_rows()
        (root / "scripts/build/kernel-records.py").resolve().stat()
        (bundle / "LICENSE").resolve().read_bytes()
        lock.stat()
        (root / "native").exists()
        (root / "python/missing").exists()
        os.listdir(directory)
        PathFinder.find_spec("pkg", [str(directory)])
        PathFinder.find_spec("absent", [str(directory)])
        os.environ.get("CUTLASS_DSL_VERSION")
        os.environ.get("TRITON_PTXAS_PATH")
        recorder.guarded(recorder.note_dist_listing, directory)
        for symbol in ("repo_root", "MISSING_IBVERBS_MESSAGE"):
            recorder.guarded(recorder.note_pydef, root / driver, symbol)
    recorder.active = False
    assert not program.unknown, program.unknown
    checks = {key: recorder.checks[key] for key in sorted(program.checks)}
    assert {"stat|src:.", "stat|src:third_party", "stat|src:scripts", "stat|src:scripts/build",
            "stat|src:third_party/sparkinfer.lock.json", "stat|src:native",
            "stat|src:scripts/build/kernel-records.py", "file|src:scripts/build/spark-package-ranges.json",
            "file|src:scripts/build/mxfp4-layouts.json", "env|CUTLASS_DSL_VERSION",
            "file|src:rust/crates/cuteafd-core/src/serving_capacity.rs",
            "file|src:rust/crates/cuteafd-core/src/dspark_verify.rs",
            "import|src:python/tools/aot|pkg"} <= checks.keys(), checks.keys()
    # Additional negative probes and magic without running external tools.
    for key in ("file|src:python/missing", "import|src:python/missing|pkg", "file-user-magic|"):
        checks[key] = cache.evaluate(roots, key)
    index = generator["source_hashes"](root)
    with (root / driver).open("a") as out:
        out.write("\nUNRELATED = 1\n")
    print(json.dumps([index, checks, generator["source_hashes"](root)]))
