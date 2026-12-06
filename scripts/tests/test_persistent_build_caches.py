"""CPU-only Docker argv and filesystem-admission gates for persistent caches."""
import importlib.util
import json
import os
import re
from pathlib import Path
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[2]
PLAN = ROOT / "scripts/build/build-cache-plan.py"
# A Spark's canonical cache root under its own home (release_remote_cache_rel).
REMOTE_CACHES = "Developer/cuteafd/peerswarm.state/caches"
# The pre-PeerSwarm root; nothing may resolve there.
_spec = importlib.util.spec_from_file_location("cuteafd_paths_legacy", ROOT / "scripts/lib/cuteafd_paths.py")
_paths = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_paths)
LEGACY = _paths.LEGACY_REMOTE_CACHE_ROOT
# wip.sh's ensure_remote_container heredoc, run on the Spark.
REMOTE_WIP_START = '"$(release_remote_cache_root)" "$kache_max_size" <<\'REMOTE\'\n'


def fixture(tmp_path, kind="ext4", device="nvme0n1p2"):
    binary = tmp_path / "bin"
    binary.mkdir()
    for name, text in {
        "findmnt": '#!/bin/sh\nprintf \'%s\\n\' \'{"filesystems":[{"source":"/dev/' + device +
                    '","fstype":"' + kind + '","options":"rw"}]}\'\n',
        "lsblk": '#!/bin/sh\nprintf "%s\\n" "' + device + '"\n',
        "docker": '#!/usr/bin/env python3\nimport json,os,sys\n'
                  'with open(os.environ["DOCKER_LOG"],"a") as f: f.write(json.dumps(sys.argv[1:])+"\\n")\n'
                  'if sys.argv[1:2] == ["run"]:\n'
                  '    from pathlib import Path\n'
                  '    mounts=[dict(part.split("=",1) for part in sys.argv[i+1].split(",") if "=" in part) for i,arg in enumerate(sys.argv[:-1]) if arg=="--mount"]\n'
                  '    for mount in mounts:\n'
                  '        source=Path(mount["src"]); assert source.exists(), source\n'
                  '        assert source.stat().st_uid == os.getuid(), source\n'
                  '        for parent in mounts:\n'
                  '            dst=Path(mount["dst"]); home=Path(parent["dst"])\n'
                  '            if dst != home and dst.is_relative_to(home):\n'
                  '                target=Path(parent["src"])/dst.relative_to(home)\n'
                  '                assert target.is_dir(), target\n'
                  '                assert target.stat().st_uid == os.getuid(), target\n'
                  'if sys.argv[1:3] == ["container","inspect"]: sys.exit(1)\n'
                  'if "inspect" in sys.argv: print("image-id")\n',
        "nvidia-smi": '#!/bin/sh\nexit 0\n',
    }.items():
        path = binary / name
        path.write_text(text)
        path.chmod(0o755)
    env = {key: value for key, value in os.environ.items()
           if not key.startswith(("CUTEAFD_", "CARGO_", "KACHE_", "SCCACHE_"))}
    env.update(HOME=str(tmp_path / "home"), PATH=str(binary) + os.pathsep + env["PATH"], CUTEAFD_CDI_CHECK="off",
               DOCKER_LOG=str(tmp_path / "docker.log"))
    return env


def plan(tmp_path, env, arch="x86_64", tc="abcd", mode="prepare"):
    return subprocess.run(["python3", str(PLAN), "--build-root", str(tmp_path / "build"),
                           "--container-home", "/container/home", "--toolchain", tc,
                           "--arch", arch, "--mode", mode], env=env,
                          text=True, capture_output=True)


def pairs(tokens, option):
    return [tokens[i + 1] for i, value in enumerate(tokens[:-1]) if value == option]


def assert_plan(tokens, env, arch="x86_64", home="/container/home"):
    mounts = pairs(tokens, "--mount")
    assert any(mount.endswith(f",dst={home}") for mount in mounts)
    for name in ("registry", "git"):
        assert f"type=bind,src={env['HOME']}/Developer/cuteafd/peerswarm.state/caches/cargo-home/{arch}/{name},dst={home}/cargo/{name}" in mounts
    for name, var in (("triton", "TRITON_CACHE_DIR"), ("torchinductor", "TORCHINDUCTOR_CACHE_DIR"),
                      ("torch-extensions", "TORCH_EXTENSIONS_DIR"), ("xdg", "XDG_CACHE_HOME"),
                      ("roce", "B12X_ROCE_CACHE_DIR")):
        assert any(f"/jit/abcd/{arch}/{name},dst={home}/{name}" in mount for mount in mounts)
        assert f"{var}={home}/{name}" in pairs(tokens, "-e")
    for name in ("kache", "sccache"):
        assert f"type=bind,src={env['HOME']}/{REMOTE_CACHES}/{name}/{arch},dst=/opt/cuteafd-{name}-cache/{arch}" in mounts


@pytest.mark.parametrize("arch", ["x86_64", "aarch64"])
def test_architecture_cache_mounts_and_warm_state(tmp_path, arch):
    env = fixture(tmp_path)
    first = plan(tmp_path, env, arch)
    assert first.returncode == 0, first.stderr
    assert_plan(first.stdout.splitlines(), env, arch)
    path = Path(env["HOME"]) / f"Developer/cuteafd/peerswarm.state/caches/jit/abcd/{arch}/triton"
    (path / "cached").write_text("warm")
    second = plan(tmp_path, env, arch)
    assert f"build cache triton: warm {path}" in second.stderr
    assert "cold" in plan(tmp_path, env, arch, tc="bcde").stderr


def test_off_ignores_all_explicit_compiler_cache_settings(tmp_path):
    env = fixture(tmp_path)
    env.update(CUTEAFD_BUILD_CACHES="off", CUTEAFD_KACHE="/missing/tool", CUTEAFD_SCCACHE_CUDA="1",
               CUTEAFD_KACHE_REMOTE="/remote")
    result = plan(tmp_path, env)
    assert result.returncode == 0, result.stderr
    assert "/Developer/cuteafd/peerswarm.state/caches/cargo-home" not in result.stdout
    assert "/Developer/cuteafd/peerswarm.state/caches/jit" not in result.stdout
    assert "/opt/cuteafd-kache" not in result.stdout
    assert "CUTEAFD_SCCACHE_CUDA=1" not in result.stdout
    assert "CUTEAFD_KACHE_REMOTE=" in result.stdout
    assert "/build/cache/cold-" in result.stdout


@pytest.mark.parametrize("kind,device", [("ext4", "sda1"), ("nfs", "nvme0n1p2"), ("ntfs3", "nvme0n1p2")])
def test_unsafe_or_non_nvme_persistent_path_falls_back(tmp_path, kind, device):
    env = fixture(tmp_path)
    # A symlinked cache root must not bypass admission; its separate mount is unsafe.
    (tmp_path / "bin/findmnt").write_text(
        '#!/usr/bin/env python3\nimport json,sys\nfrom pathlib import Path\n'
        f'cache=Path({env["HOME"]!r})/{REMOTE_CACHES!r}\n'
        'persistent=any(Path(arg).is_relative_to(cache) for arg in sys.argv[1:])\n'
        f'kind={kind!r} if persistent else "ext4"\n'
        f'device={device!r} if persistent else "nvme0n1p2"\n'
        'print(json.dumps({"filesystems":[{"source":"/dev/"+device,"fstype":kind,"options":"rw"}]}))\n')
    # findmnt checks an existing parent, so create the candidates first.
    for name in ("cargo-home/x86_64/registry", "cargo-home/x86_64/git", "jit/abcd/x86_64",
                 "kache/x86_64", "sccache/x86_64"):
        (Path(env["HOME"]) / REMOTE_CACHES / name).mkdir(parents=True, exist_ok=True)
    (tmp_path / "bin/lsblk").write_text('#!/bin/sh\nprintf "%s\\n" "$5"\n')
    result = plan(tmp_path, env)
    assert result.returncode == 0, result.stderr
    assert "warning:" in result.stderr and "using per-build directory" in result.stderr
    assert f"src={tmp_path}/build/cache/cargo-registry," in result.stdout
    assert "src=" + env["HOME"] + "/" + REMOTE_CACHES + "/" not in result.stdout


def test_dry_plan_has_no_side_effects(tmp_path):
    env = fixture(tmp_path)
    result = plan(tmp_path, env, mode="dry")
    assert result.returncode == 0, result.stderr
    assert not (tmp_path / "build").exists()
    assert not Path(env["HOME"]).exists()
    assert "cold" in result.stderr


@pytest.mark.parametrize("entry", ["dev", "release", "wip", "remote-release", "remote-wip"])
@pytest.mark.parametrize("enabled", [True, False])
def test_docker_mounts_reach_each_entrypoint(tmp_path, entry, enabled):
    env = fixture(tmp_path)
    env["CUTEAFD_BUILD_CACHES"] = "on" if enabled else "off"
    env["HF_HOME"] = str(tmp_path / "hf")
    if entry == "dev":
        result = subprocess.run(["bash", str(ROOT / "scripts/build/cuteafd-dev.sh"), "cpu", "--", "true"],
                                env=env, capture_output=True, text=True)
    else:
        text = (ROOT / ("build.sh" if "release" in entry else "wip.sh")).read_text()
        prefix = 'set -euo pipefail\n'
        prefix += f'source "{ROOT}/scripts/build/build-caches.sh"\n'
        prefix += f'source "{ROOT}/scripts/build/compiler-cache.sh"\n'
        prefix += f'source "{ROOT}/scripts/lib/cdi-gpus.sh"; export_gpu_uuid=uuid\n'
        prefix += 'cuteafd_build_cache_defaults\n'
        if entry == "release":
            prefix += f'repo_root="{ROOT}"; release_build_root="{tmp_path}/build"; release_source_parent="$release_build_root"; release_toolchain_hash=abcd\n'
            prefix += 'release_die() { exit 2; }; release_build_container_home() { printf /container/home; }\n'
            body = text[text.index('compiler_cache_args=()\nmapfile'):] if 'compiler_cache_args=()\nmapfile' in text else text[text.index('compiler_cache_args=()\ncache_plan='):]
            body = body[:body.index('timeout --foreground "$export_timeout"')]
            prefix += body + '\ndocker run "${compiler_cache_args[@]}" image true\n'
        elif entry == "wip":
            prefix += f'coordinator_container=test; COORDINATOR_DOCKER_DEV=image; RELEASE_COORDINATOR_GPU_UUID=uuid; hf_home="{tmp_path}/hf"; wip_mount_root="{tmp_path}/build"; wip_toolchain_hash=abcd; WIP_ROOT="$wip_mount_root"\n'
            prefix += 'release_die() { printf "%s\\n" "$*" >&2; exit 2; }; mkdir -p "$wip_mount_root"\n'
            body = text[text.index('ensure_local_container() {'):text.index('\nensure_remote_container()')]
            prefix += body + '\nensure_local_container\n'
        elif entry == "remote-wip":
            body = text.split(REMOTE_WIP_START, 1)[1].split('\nREMOTE', 1)[0]
            # Execute the real remote heredoc with the staged helper and host-native identity.
            args = ['container', 'image', '1', '__unset__', '__unset__', str(ROOT), '__none__', '__default__',
                    __import__('base64').b64encode((ROOT/'scripts/build/assert-build-filesystem.py').read_bytes()).decode(),
                    '1', 'on' if enabled else 'off', 'abcd', str(Path(env["HOME"]) / REMOTE_CACHES)]
            result = subprocess.run(['bash', '-s', '--', *args], input=body, env=env, text=True, capture_output=True)
        else:
            body = text.split('build_spark_release_leg() {', 1)[1].split("<<'REMOTE'\n", 1)[1].split('\nREMOTE', 1)[0]
            # Cache setup + exact Docker export argv.
            begin = body.index('container_home=/tmp/cuteafd-home')
            end = body.index('(( spark_export_status == 0 ))')
            body = body[begin:end]
            prefix += f'cd "{ROOT}"; release_build_root="{tmp_path}/build"; remote_dir="{tmp_path}/remote"; export_container=test; dev_image=image\n'
            prefix += 'compiler_cache_args=(); native_build_env_args=(); release_build_root_args=(); spark_tp_roles=; expert_families=; bf16_families=; audio_aot=OFF\n'
            prefix += body + '\n'
        if entry != "remote-wip":
            result = subprocess.run(['bash', '-c', prefix], env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    runs = [json.loads(line) for line in Path(env["DOCKER_LOG"]).read_text().splitlines()]
    argv = next(tokens for tokens in runs if tokens[0] == 'run')
    assert f'{os.getuid()}:{os.getgid()}' in pairs(argv, '--user') or entry == 'release'
    assert 'CUTEAFD_BUILD_CACHES=' + ('on' if enabled else 'off') in pairs(argv, '-e')
    mounts = pairs(argv, '--mount')
    assert bool([m for m in mounts if '/cargo-home/' in m]) == enabled
    assert bool([m for m in mounts if '/jit/' in m]) == enabled
    if entry != 'dev':
        assert bool([m for m in mounts if '/opt/cuteafd-kache-cache/' in m]) == enabled
        assert bool([m for m in mounts if '/opt/cuteafd-sccache-cache/' in m]) == enabled
    if 'wip' in entry:
        assert 'HOME=/wip/home' in pairs(argv, '-e')
        assert any(value.endswith(':/wip') for value in pairs(argv, '-v'))


def test_remote_release_export_without_build_root_uses_the_hosts_cache_root(tmp_path):
    """The Spark release leg with no CUTEAFD_RELEASE_BUILD_ROOT (the default release
    config) runs only what its heredoc sets up, inside the staged source tree (which
    carries its own peerswarm.toml) on a host with no outer checkout: the
    release-cache-fallback must resolve under the host's canonical cache root (the
    caller's release_remote_cache_root argument), never /builds (the v8.0.0-rc1
    failure) and never inside the staging tree."""
    env = fixture(tmp_path)
    env.pop("PEERSWARM_CACHES", None)
    env.pop("PEERSWARM_ROOT", None)
    text = (ROOT / "build.sh").read_text()
    call, body = text.split('build_spark_release_leg() {', 1)[1].split("<<'REMOTE'\n", 1)
    body = body.split('\nREMOTE', 1)[0]
    assert call.rstrip().endswith('"$(release_remote_cache_root)" "${CUTEAFD_PMUL_AOT_ROOT:+pmul}"')
    caches = Path(env["HOME"]) / REMOTE_CACHES
    staged = caches / "builds/release-source-test"
    for relative in ("scripts/build/build-caches.sh", "scripts/build/build-cache-plan.py",
                     "scripts/build/assert-build-filesystem.py", "scripts/build/kache-max-size.py",
                     "scripts/build/dev-toolchain.py", "scripts/build/install-dev-cache-tools.sh",
                     "scripts/build/install-nsys.sh", "scripts/lib/cuteafd_paths.py",
                     "docker/Dockerfile.dev", "docker/entrypoint.sh", "peerswarm.toml"):
        (staged / relative).parent.mkdir(parents=True, exist_ok=True)
        (staged / relative).write_bytes((ROOT / relative).read_bytes())
    begin = body.index('container_home=/tmp/cuteafd-home')
    setup = [line for line in body[:begin].splitlines()
             if line.startswith('source scripts/') or line.startswith('export CUTEAFD_CACHE_ROOT=')]
    assert any(line == 'export CUTEAFD_CACHE_ROOT="${23:?}"' for line in setup), setup
    script = 'set -euo pipefail\n' + f'cd "{staged}"\n' + '\n'.join(setup) + '\ncuteafd_build_cache_defaults\n'
    script += f'release_build_root=; remote_dir="{staged}"; export_container=test; dev_image=image\n'
    script += 'compiler_cache_args=(); native_build_env_args=(); release_build_root_args=(); spark_tp_roles=; expert_families=; bf16_families=; audio_aot=OFF\n'
    script += body[begin:body.index('(( spark_export_status == 0 ))')] + '\n'
    args = ['__legacy__'] * 22 + [str(caches), '']
    result = subprocess.run(['bash', '-c', script, 'remote', *args], env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    argv = next(tokens for tokens in (json.loads(line) for line in Path(env["DOCKER_LOG"]).read_text().splitlines())
                if tokens[0] == 'run')
    sources = [dict(part.split("=", 1) for part in value.split(",") if "=" in part)["src"]
               for value in pairs(argv, '--mount')]
    assert sources and all(Path(source).is_relative_to(caches) for source in sources), sources
    assert not any(Path(source).is_relative_to(staged) for source in sources), sources
    assert any("/builds/release-cache-fallback/" in source for source in sources), sources


@pytest.mark.parametrize("enabled", [True, False])
def test_staged_spark_helpers_use_the_wip_hosts_cache_root(tmp_path, enabled):
    """The Spark leg runs the remote heredoc against only the helpers wip.sh stages
    (no checkout, no peerswarm.toml): every cache must follow the host's WIP root
    under peerswarm.state/caches, and nothing may resolve to the pre-PeerSwarm root."""
    env = fixture(tmp_path)
    env["CUTEAFD_BUILD_CACHES"] = "on" if enabled else "off"
    env["HF_HOME"] = str(tmp_path / "hf")
    text = (ROOT / "wip.sh").read_text()
    staging_code = text.split('ensure_remote_container() {', 1)[1].split('\n  ssh -o BatchMode=yes "$host" bash -s', 1)[0]
    staged = re.findall(r'"\$repo_root/(scripts/[^"]+)"', staging_code)
    assert "scripts/build/build-cache-plan.py" in staged and "scripts/lib/cuteafd_paths.py" in staged
    home = Path(env["HOME"])
    caches = home / REMOTE_CACHES
    helper = caches / "kache-helper"
    for relative in staged:
        (helper / relative).parent.mkdir(parents=True, exist_ok=True)
        (helper / relative).write_bytes((ROOT / relative).read_bytes())
    body = text.split(REMOTE_WIP_START, 1)[1].split('\nREMOTE', 1)[0]
    args = ['container', 'image', '1', '__unset__', '__unset__', str(helper), '__none__', '__default__',
            __import__('base64').b64encode((ROOT / 'scripts/build/assert-build-filesystem.py').read_bytes()).decode(),
            '1', 'on' if enabled else 'off', 'abcd', str(caches)]
    result = subprocess.run(['bash', '-s', '--', *args], input=body, env=env, text=True, capture_output=True)
    assert result.returncode == 0, result.stdout + result.stderr
    argv = next(tokens for tokens in (json.loads(line) for line in Path(env["DOCKER_LOG"]).read_text().splitlines())
                if tokens[0] == 'run')
    sources = [dict(part.split("=", 1) for part in value.split(",") if "=" in part)["src"]
               for value in pairs(argv, '--mount')]
    sources += [value.split(":", 1)[0] for value in pairs(argv, '-v') if value.endswith(":/wip")]
    assert sources and all(Path(source).is_relative_to(caches) for source in sources), sources
    assert bool([source for source in sources if "/cargo-home/" in source]) == enabled
    assert not (home / LEGACY).exists()


def test_staged_spark_helpers_nested_wip_root_keeps_canonical_cache_root(tmp_path):
    """Nested custom WIP_ROOT paths (e.g. builds/configured/wip) must resolve
    CUTEAFD_CACHE_ROOT to the canonical cache root, never .../builds."""
    rel_root, rel_caches = f"{REMOTE_CACHES}/builds/configured/wip", REMOTE_CACHES
    env = fixture(tmp_path)
    env["CUTEAFD_BUILD_CACHES"] = "on"
    env["HF_HOME"] = str(tmp_path / "hf")
    text = (ROOT / "wip.sh").read_text()
    staging_code = text.split('ensure_remote_container() {', 1)[1].split('\n  ssh -o BatchMode=yes "$host" bash -s', 1)[0]
    staged = re.findall(r'"\$repo_root/(scripts/[^"]+)"', staging_code)
    home = Path(env["HOME"])
    helper = home / REMOTE_CACHES / "kache-helper"
    for relative in staged:
        (helper / relative).parent.mkdir(parents=True, exist_ok=True)
        (helper / relative).write_bytes((ROOT / relative).read_bytes())
    wip_root = home / rel_root
    caches = home / rel_caches
    body = text.split(REMOTE_WIP_START, 1)[1].split('\nREMOTE', 1)[0]
    args = ['container', 'image', '1', '__unset__', '__unset__', str(helper), '__none__', str(wip_root),
            __import__('base64').b64encode((ROOT / 'scripts/build/assert-build-filesystem.py').read_bytes()).decode(),
            '1', 'on', 'abcd', str(caches)]
    result = subprocess.run(['bash', '-s', '--', *args], input=body, env=env, text=True, capture_output=True)
    assert result.returncode == 0, result.stdout + result.stderr
    argv = next(tokens for tokens in (json.loads(line) for line in Path(env["DOCKER_LOG"]).read_text().splitlines())
                if tokens[0] == 'run')
    mount_sources = [dict(part.split("=", 1) for part in value.split(",") if "=" in part)["src"]
                     for value in pairs(argv, '--mount')]
    assert mount_sources
    for src in mount_sources:
        p = Path(src)
        assert p.is_relative_to(caches), f"{src} not under {caches}"
        if p != wip_root / "container-home":
            assert not p.is_relative_to(caches / "builds"), f"cache leaked into builds/: {src}"
    assert any(src == str(caches / "cargo-home") or src.startswith(str(caches / "cargo-home") + "/") for src in mount_sources), mount_sources
    assert f"{wip_root}:/wip" in pairs(argv, '-v')


@pytest.mark.parametrize(
    ("remote_root", "expected_builds"),
    [
        ("/home/agent/Developer/cuteafd/peerswarm.state/caches/builds/configured/wip",
         "/home/agent/Developer/cuteafd/peerswarm.state/caches/builds"),
        # wip.sh admits no other remote root, so nothing else is searched for reuse.
        (f"/home/agent/{LEGACY}/builds/configured/wip", None),
        ("/home/agent/elsewhere/wip", None),
    ],
)
def test_wip_reuse_role_remote_nested_wip_root_uses_canonical_builds_root(tmp_path, remote_root, expected_builds):
    """Remote wip_reuse_role must search the canonical builds root rather than
    dirname(root) when WIP_ROOT is nested under builds/."""
    env = fixture(tmp_path)
    ssh_log = tmp_path / "ssh.log"
    ssh_stub = tmp_path / "bin/ssh"
    ssh_stub.write_text(f"#!/usr/bin/env bash\nprintf '%s\\n' \"$*\" >> {ssh_log}\nexit 1\n")
    ssh_stub.chmod(0o755)
    text = (ROOT / "wip.sh").read_text()
    fn = text[text.index('wip_reuse_role() {'):text.index('\necho "== ensuring persistent WIP development containers =="')]
    script = (
        f"set -u\nsource {ROOT}/scripts/lib/release-common.sh\nrepo_root={ROOT}\nslot=test-slot\nwip_generation=1\n"
        f"{fn}\n"
        f"wip_reuse_role spark-expert ostrich {remote_root} deadbeef || true\n"
    )
    result = subprocess.run(['bash', '-c', script], env=env, text=True, capture_output=True)
    assert result.returncode == 0, result.stdout + result.stderr
    if expected_builds is None:
        assert not ssh_log.exists()
        return
    logged = ssh_log.read_text()
    assert f"--builds {expected_builds}" in logged, logged


def test_legacy_root_container_refused_without_mutation(tmp_path):
    env = fixture(tmp_path)
    docker = tmp_path / 'bin/docker'
    docker.write_text('#!/usr/bin/env python3\nimport json,os,sys\n'
                      'with open(os.environ["DOCKER_LOG"],"a") as f: f.write(json.dumps(sys.argv[1:])+"\\n")\n'
                      'print("" if "{{.Config.User}}" in sys.argv else "image-id")\n')
    text = (ROOT / 'wip.sh').read_text()
    body = text[text.index('ensure_local_container() {'):text.index('\nensure_remote_container()')]
    script = 'set -euo pipefail\ncoordinator_container=legacy; COORDINATOR_DOCKER_DEV=image\n'
    script += 'release_die() { printf "%s\\n" "$*" >&2; exit 2; }\n' + body + '\nensure_local_container\n'
    result = subprocess.run(['bash', '-c', script], env=env, text=True, capture_output=True)
    assert result.returncode == 2
    assert 'legacy root WIP container' in result.stderr and 'run.sh --wip still works' in result.stderr
    calls = [json.loads(line) for line in Path(env['DOCKER_LOG']).read_text().splitlines()]
    assert all('inspect' in call for call in calls)


def test_cargo_offline_probe_and_locked_builds(tmp_path):
    env = fixture(tmp_path)
    cargo = tmp_path / 'bin/cargo'
    cargo.write_text('#!/bin/sh\nexit 0\n')
    cargo.chmod(0o755)
    script = f'source "{ROOT}/scripts/build/build-caches.sh"; cuteafd_build_cache_cargo_offline fake/Cargo.toml; printf "%s" "${{CARGO_NET_OFFLINE:-unset}}"'
    result = subprocess.run(['bash', '-c', script], env=env, text=True, capture_output=True, check=True)
    assert result.stdout.endswith('true')
    cargo.write_text('#!/bin/sh\nexit 1\n')
    result = subprocess.run(['bash', '-c', script], env=env, text=True, capture_output=True, check=True)
    assert result.stdout.endswith('unset')
    # Both artifact scripts build every host-ISA daemon through one locked helper.
    assert re.search(r'cargo build --locked ', (ROOT/'scripts/build/host-isa.sh').read_text())
    for name in ('build-release-artifacts.sh', 'build-wip-artifacts.sh'):
        assert 'cuteafd_host_isa_cargo_build ' in (ROOT/'scripts/build'/name).read_text()


@pytest.mark.parametrize("arch", ["x86_64", "aarch64"])
@pytest.mark.parametrize("enabled", [True, False])
def test_every_planned_directory_and_nested_target_precreated(tmp_path, arch, enabled):
    env = fixture(tmp_path)
    env["CUTEAFD_BUILD_CACHES"] = "on" if enabled else "off"
    result = plan(tmp_path, env, arch)
    assert result.returncode == 0, result.stderr
    mounts = [dict(part.split("=", 1) for part in value.split(",") if "=" in part)
              for value in pairs(result.stdout.splitlines(), "--mount")]
    host_home = tmp_path / "build/container-home"
    for mount in mounts:
        source = Path(mount["src"])
        assert source.is_dir() and source.stat().st_uid == os.getuid()
        destination = Path(mount["dst"])
        if destination.is_relative_to("/container/home"):
            target = host_home / destination.relative_to("/container/home")
            assert target.is_dir() and target.stat().st_uid == os.getuid()


def test_foreign_owned_nested_target_names_path_and_manual_fix(tmp_path):
    import importlib.util
    from unittest.mock import patch

    spec = importlib.util.spec_from_file_location("cache_plan_owner", PLAN)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    env = fixture(tmp_path)
    target = tmp_path / "build/container-home/cargo/git"
    target.mkdir(parents=True)
    real_stat = Path.stat

    def stat(path, *args, **kwargs):
        result = real_stat(path, *args, **kwargs)
        if path == target:
            values = list(result)
            values[4] = os.getuid() + 1
            return os.stat_result(values)
        return result

    with patch.dict(os.environ, env, clear=True), patch.object(Path, "stat", stat), patch.object(
        module, "nvme_cache"
    ), patch.object(module.filesystem, "check_path"), patch.object(
        __import__("sys"), "argv", [str(PLAN), "--build-root", str(tmp_path / "build"),
                                  "--container-home", "/container/home", "--toolchain", "abcd"]
    ):
        with pytest.raises(ValueError) as error:
            module.main()
    assert str(target) in str(error.value)
    assert "fresh WIP instance" in str(error.value)
    assert "agent-sudo chown" in str(error.value)


def test_plan_carries_kache_max_size_into_the_container(tmp_path):
    env = fixture(tmp_path)
    explicit = plan(tmp_path, {**env, "CUTEAFD_KACHE_MAX_SIZE": "150GiB"})
    assert explicit.returncode == 0, explicit.stderr
    assert "CUTEAFD_KACHE_MAX_SIZE=150GiB" in pairs(explicit.stdout.splitlines(), "-e")
    default = [value for value in pairs(plan(tmp_path, env).stdout.splitlines(), "-e")
               if value.startswith("CUTEAFD_KACHE_MAX_SIZE=")]
    assert len(default) == 1 and re.fullmatch(r"CUTEAFD_KACHE_MAX_SIZE=[0-9]+GiB", default[0])
    invalid = plan(tmp_path, {**env, "CUTEAFD_KACHE_MAX_SIZE": "lots"})
    assert invalid.returncode == 2 and "CUTEAFD_KACHE_MAX_SIZE must be" in invalid.stderr
    off = plan(tmp_path, {**env, "CUTEAFD_BUILD_CACHES": "off", "CUTEAFD_KACHE_MAX_SIZE": "150GiB"})
    assert off.returncode == 0 and "CUTEAFD_KACHE_MAX_SIZE" not in off.stdout


def remote_wip_run(tmp_path, env, kache_max_size):
    """Run wip.sh's real Spark heredoc against the checkout's helpers; the docker run argv."""
    body = (ROOT / "wip.sh").read_text().split(REMOTE_WIP_START, 1)[1].split('\nREMOTE', 1)[0]
    args = ['container', 'image', '1', '__unset__', '__unset__', str(ROOT), '__none__', '__default__',
            __import__('base64').b64encode((ROOT/'scripts/build/assert-build-filesystem.py').read_bytes()).decode(),
            '1', 'on', 'abcd', str(Path(env["HOME"]) / REMOTE_CACHES), kache_max_size]
    result = subprocess.run(['bash', '-s', '--', *args], input=body, env=env, text=True, capture_output=True)
    assert result.returncode == 0, result.stdout + result.stderr
    runs = [json.loads(line) for line in Path(env["DOCKER_LOG"]).read_text().splitlines()]
    return pairs(next(tokens for tokens in runs if tokens[0] == 'run'), '-e')


def test_remote_wip_leg_forwards_the_operators_kache_cap(tmp_path):
    env = fixture(tmp_path)
    env["HF_HOME"] = str(tmp_path / "hf")
    assert "CUTEAFD_KACHE_MAX_SIZE=150GiB" in remote_wip_run(tmp_path, env, "150GiB")
    Path(env["DOCKER_LOG"]).unlink()
    # Unset, the Spark sizes its own store from its own disk.
    sized = [value for value in remote_wip_run(tmp_path, env, "__unset__") if value.startswith("CUTEAFD_KACHE_MAX_SIZE=")]
    assert len(sized) == 1 and re.fullmatch(r"CUTEAFD_KACHE_MAX_SIZE=[0-9]+GiB", sized[0])
    text = (ROOT / "wip.sh").read_text()
    staging = text.split('ensure_remote_container() {', 1)[1].split("<<'REMOTE'", 1)[0]
    assert 'kache_max_size="$(wip_kache_max_size_arg)" || exit 2' in staging


def wip_function(name):
    text = (ROOT / "wip.sh").read_text()
    start = text.index(name + '() {')
    return text[start:text.index('\n}\n', start) + 3]


def cap_script(tmp_path, call):
    return (f'set -euo pipefail\nrepo_root={ROOT}\nsource "{ROOT}/scripts/build/compiler-cache.sh"\n'
            'release_die() { printf "%s\\n" "$*" >&2; exit 2; }\n'
            + wip_function('wip_kache_max_size_arg') + wip_function('wip_kache_cap') + call)


@pytest.mark.parametrize("host", ["", "rhea"])
def test_every_wip_build_resolves_the_kache_cap_on_the_stores_host(tmp_path, host):
    """A reused container keeps its creation-time env, so each build's docker exec
    carries a cap resolved now: the override, else the store's own free space."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("kache_max_size", ROOT / "scripts/build/kache-max-size.py")
    sizes = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sizes)
    env = fixture(tmp_path)
    store = tmp_path / "remote-home" / REMOTE_CACHES / "kache/aarch64"
    store.mkdir(parents=True)
    calls = tmp_path / "calls"
    (tmp_path / "bin/docker").write_text(
        '#!/usr/bin/env bash\nprintf "%s\\n" "$*" >> "' + str(calls) + '"\n'
        '[[ "$1 $2" == "inspect -f" && "$3" == *"/opt/cuteafd-kache-cache/aarch64"* ]] && printf "%s\\n" "' + str(store) + '"\n')
    (tmp_path / "bin/ssh").write_text('#!/usr/bin/env bash\nwhile [[ "$1" == -o ]]; do shift 2; done\n'
                                       'printf "ssh %s\\n" "$1" >> "' + str(calls) + '"\nshift\nexec bash -c "$*"\n')
    for name in ("docker", "ssh"):
        (tmp_path / "bin" / name).chmod(0o755)
    call = f'wip_kache_cap "{host}" spark aarch64\n'
    result = subprocess.run(['bash', '-c', cap_script(tmp_path, call)], env=env, text=True, capture_output=True)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == sizes.resolve(store, env={})
    assert (f"ssh {host}" in calls.read_text()) == bool(host)
    explicit = subprocess.run(['bash', '-c', cap_script(tmp_path, call)], env={**env, "CUTEAFD_KACHE_MAX_SIZE": "77GiB"},
                              text=True, capture_output=True)
    assert explicit.returncode == 0 and explicit.stdout.strip() == "77GiB"
    invalid = subprocess.run(['bash', '-c', cap_script(tmp_path, call)], env={**env, "CUTEAFD_KACHE_MAX_SIZE": "77G"},
                             text=True, capture_output=True)
    assert invalid.returncode == 2 and "invalid CUTEAFD_KACHE_MAX_SIZE" in invalid.stderr
    # An unlocatable store leaves the cap to the container's view of its bind mount.
    store_missing = subprocess.run(['bash', '-c', cap_script(tmp_path, f'wip_kache_cap "{host}" spark x86_64\n')],
                                   env=env, text=True, capture_output=True)
    assert store_missing.returncode == 0 and store_missing.stdout == "\n" and "cannot size the kache store" in store_missing.stderr


def test_coordinator_and_spark_build_execs_carry_this_builds_kache_cap():
    text = (ROOT / "wip.sh").read_text()
    coordinator = text[text.index('build_coordinator() {'):]
    assert 'kache_cap="$(wip_kache_cap \'\' "$coordinator_container" "$(uname -m)")" || exit 2' in coordinator
    assert '-e "CUTEAFD_KACHE_MAX_SIZE=$kache_cap"' in coordinator.split('local -a coordinator_build=', 1)[0]
    spark = text[text.index('build_expert() ('):]
    assert 'kache_cap="$(wip_kache_cap "$seed_host" "$spark_container" aarch64)" || exit 2' in spark
    build = spark.split('build_command="docker exec -i ', 1)[1].split('\n', 1)[0]
    assert "-e 'CUTEAFD_KACHE=$cache_wrapper' -e 'CUTEAFD_KACHE_MAX_SIZE=$kache_cap'" in build


def test_remote_wip_leg_ignores_a_kache_cap_inherited_from_the_remote_shell(tmp_path):
    """Only the cap forwarded from raptor overrides the Spark's own sizing: one set
    in the Spark's shell environment must neither win nor break the plan."""
    env = fixture(tmp_path)
    env["HF_HOME"] = str(tmp_path / "hf")
    for inherited in ("7TiB", "not-a-size"):
        remote = {**env, "CUTEAFD_KACHE_MAX_SIZE": inherited}
        caps = [value for value in remote_wip_run(tmp_path, remote, "__unset__") if value.startswith("CUTEAFD_KACHE_MAX_SIZE=")]
        assert len(caps) == 1 and re.fullmatch(r"CUTEAFD_KACHE_MAX_SIZE=[0-9]+GiB", caps[0]), caps
        Path(env["DOCKER_LOG"]).unlink()
        assert "CUTEAFD_KACHE_MAX_SIZE=150GiB" in remote_wip_run(tmp_path, remote, "150GiB")
        Path(env["DOCKER_LOG"]).unlink()
