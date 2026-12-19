"""``mcq postpublish-inputs`` against a fake Hub: the audit exists only after an exact token-free check."""
import hashlib
import json
from pathlib import Path
import sys

import pytest
from huggingface_hub.hf_api import RepoFile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mcq import cli, mc_postpublish, postpublish_inputs as inputs, publish

REPO, COMMIT = "org/model", "c" * 40
ATTRIBUTES = b"*.safetensors filter=lfs diff=lfs merge=lfs -text\n"


def blob(data):
    return hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()


class FakeHub:
    """The one call the check makes: the pinned tree, as the Hub lists it."""

    def __init__(self, tree):
        self.tree, self.calls = tree, []

    def list_repo_tree(self, repo, revision=None, recursive=False, repo_type=None):
        self.calls.append((repo, revision, recursive, repo_type))
        return [RepoFile(path=name, size=row["bytes"], oid=row["git"],
                         lfs=dict(oid=row["lfs"], size=row["bytes"], pointerSize=130) if row["lfs"] else None)
                for name, row in self.tree.items()]


@pytest.fixture
def published(tmp_path):
    """A package, its passed publish receipt in the run root and the matching Hub tree."""
    package, root = tmp_path / "output", tmp_path / "run"
    package.mkdir()
    root.mkdir()
    contents = {"config.json": b'{"a": 1}\n', "README.md": b"# card\n", "tokenizer.json": b"t" * 64,
                "experts-00001-of-00002.safetensors": b"\x01" * 100, "experts-00002-of-00002.safetensors": b"\x02" * 101}
    large = {"tokenizer.json"}  # The Hub stores a large regular file as LFS.
    manifest, tree = {}, {}
    for name, data in contents.items():
        (package / name).write_bytes(data)
        sha256, lfs = hashlib.sha256(data).hexdigest(), name.endswith(".safetensors") or name in large
        manifest[name] = dict(bytes=len(data), blob=sha256 if lfs else blob(data), sha256=sha256)
        tree[name] = dict(bytes=len(data), git=blob(data), lfs=sha256 if lfs else None)
    tree[".gitattributes"] = dict(bytes=len(ATTRIBUTES), git=blob(ATTRIBUTES), lfs=None)
    receipt = dict(schema=publish.SCHEMA, status="passed", repo=REPO, private=False, revision=COMMIT,
                   files=len(manifest), manifest=manifest, xet=False)
    (root / "publish-receipt.json").write_text(json.dumps(receipt))
    return dict(package=package, root=root, tree=tree, receipt=receipt)


def build(published, attributes=ATTRIBUTES):
    hub = FakeHub(published["tree"])
    return inputs.build(published["root"], api=hub, fetch=lambda repo, revision: attributes), hub


def rewrite(published, **changes):
    (published["root"] / "publish-receipt.json").write_text(json.dumps(dict(published["receipt"], **changes)))


def refused(published, match, **kwargs):
    with pytest.raises(ValueError, match=match):
        build(published, **kwargs)
    assert not (published["root"] / "postpublish/audit.json").exists()


def test_exact_tree_writes_a_packet_and_audit_that_stage_accepts(published, tmp_path):
    result, hub = build(published)
    assert hub.calls == [(REPO, COMMIT, True, "model")]
    assert result["status"] == inputs.AUDIT_STATUS and result["files"] == 6 and result["lfs_files"] == 3
    target = published["root"] / "postpublish"
    packet, audit = json.loads((target / "packet.json").read_text()), json.loads((target / "audit.json").read_text())
    assert audit["status"] == "anonymous-exact-tree-sizes-and-payload-identities-verified"
    assert audit["commit"] == COMMIT and audit["token"] is False
    assert audit["packet_sha256"] == hashlib.sha256((target / "packet.json").read_bytes()).hexdigest()
    assert audit["receipt_sha256"] == hashlib.sha256((published["root"] / "publish-receipt.json").read_bytes()).hexdigest()
    assert packet["copy_files"] == packet["copies"] == {} and packet["new_files"].keys() == audit["files"].keys()
    assert audit["files"]["config.json"] == dict(bytes=9, sha256=hashlib.sha256(b'{"a": 1}\n').hexdigest(),
                                                 storage="git", git_blob=blob(b'{"a": 1}\n'))
    assert audit["files"]["tokenizer.json"]["storage"] == "lfs" and "git_blob" not in audit["files"]["tokenizer.json"]
    assert audit["files"][".gitattributes"]["git_blob"] == blob(ATTRIBUTES)
    assert (target / "gitattributes").read_bytes() == ATTRIBUTES
    # The real consumer: mc_postpublish accepts the pair and stages the package from hard links.
    mc_postpublish.verified_inputs(target / "packet.json", target / "audit.json")
    staged = mc_postpublish.stage(published["package"], tmp_path / "stage", target / "packet.json",
                                  target / "audit.json", target / "gitattributes", tmp_path / "stage-receipt.json")
    assert staged["status"] == "hardlinks-staged" and staged["commit"] == COMMIT and len(staged["files"]) == 6
    snapshot = Path(staged["repo"]) / "snapshots" / COMMIT
    assert (snapshot / "config.json").stat().st_ino == (published["package"] / "config.json").stat().st_ino
    assert staged["files"]["config.json"]["oid"] == blob(b'{"a": 1}\n')
    assert staged["files"]["tokenizer.json"]["oid"] == hashlib.sha256(b"t" * 64).hexdigest()


def test_a_missing_published_file_refuses(published):
    del published["tree"]["config.json"]
    refused(published, r"differs from the receipt: missing \['config.json'\]")


def test_an_unexpected_published_file_refuses(published):
    published["tree"]["stray.bin"] = dict(bytes=1, git="0" * 40, lfs=None)
    refused(published, r"unexpected \['stray.bin'\]")


@pytest.mark.parametrize("name", ["experts-00001-of-00002.safetensors", "config.json"])
def test_a_size_mismatch_refuses(published, name):
    published["tree"][name]["bytes"] += 1
    refused(published, "published size differs from the receipt: " + name)


def test_an_lfs_oid_mismatch_refuses(published):
    published["tree"]["experts-00002-of-00002.safetensors"]["lfs"] = "f" * 64
    refused(published, "published identity differs from the receipt: experts-00002")


def test_a_git_blob_mismatch_refuses(published):
    published["tree"]["README.md"]["git"] = "0" * 40
    refused(published, "published identity differs from the receipt: README.md")


def test_a_shard_published_as_a_regular_file_refuses(published):
    name = "experts-00001-of-00002.safetensors"
    published["tree"][name]["lfs"] = None
    published["receipt"]["manifest"][name]["blob"] = published["tree"][name]["git"]
    rewrite(published)
    refused(published, "published shard is not an LFS object")


def test_the_fetched_attributes_must_be_the_published_ones(published):
    refused(published, "fetched .gitattributes differs", attributes=ATTRIBUTES + b"x")
    del published["tree"][".gitattributes"]
    refused(published, "no .gitattributes")


def test_a_failed_check_removes_an_earlier_audit(published):
    build(published)
    assert (published["root"] / "postpublish/audit.json").exists()
    published["tree"]["config.json"]["bytes"] += 1
    refused(published, "published size differs")
    assert not (published["root"] / "postpublish/packet.json").exists()


@pytest.mark.parametrize("damage", ["missing", "malformed", "not-passed", "private"])
def test_a_rerun_with_a_broken_receipt_leaves_no_earlier_audit_or_packet(published, damage):
    """``stage`` reads only the packet and the audit: a pair from an earlier passing run must not
    survive a rerun whose receipt is gone, unreadable or refused."""
    build(published)
    target, receipt = published["root"] / "postpublish", published["root"] / "publish-receipt.json"
    assert (target / "audit.json").exists() and (target / "packet.json").exists()
    if damage == "missing":
        receipt.unlink()
    elif damage == "malformed":
        receipt.write_text("{not json")
    else:
        rewrite(published, **(dict(status="failed") if damage == "not-passed" else dict(private=True)))
    hub = FakeHub(published["tree"])
    with pytest.raises((ValueError, OSError)):
        inputs.build(published["root"], api=hub, fetch=lambda repo, revision: ATTRIBUTES)
    assert hub.calls == [] and not (target / "audit.json").exists() and not (target / "packet.json").exists()
    with pytest.raises(OSError):
        mc_postpublish.verified_inputs(target / "packet.json", target / "audit.json")


@pytest.mark.parametrize("changes,match", [
    (dict(status="dry-run"), "needs a passed mcq publish receipt"),
    (dict(schema="other"), "needs a passed mcq publish receipt"),
    (dict(private=True), "private repository"),
    (dict(revision="main"), "does not pin a published commit"),
    (dict(files=99), "differs from its file count"),
])
def test_only_a_passed_public_pinned_receipt_is_accepted(published, changes, match):
    rewrite(published, **changes)
    hub = FakeHub(published["tree"])
    with pytest.raises(ValueError, match=match):
        inputs.build(published["root"], api=hub, fetch=lambda repo, revision: ATTRIBUTES)
    assert hub.calls == [] and not (published["root"] / "postpublish/audit.json").exists()


def test_the_real_check_is_made_without_a_token_and_online(published, monkeypatch, capsys):
    import huggingface_hub
    seen = {}

    def api(**kwargs):
        seen.update(kwargs)
        return FakeHub(published["tree"])

    monkeypatch.setattr(huggingface_hub, "HfApi", api)
    monkeypatch.setattr(inputs, "fetch_attributes", lambda repo, revision: ATTRIBUTES)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    with pytest.raises(ValueError, match="unset HF_HUB_OFFLINE"):
        cli.main(["postpublish-inputs", "--root", str(published["root"])])
    monkeypatch.delenv("HF_HUB_OFFLINE")
    cli.main(["postpublish-inputs", "--root", str(published["root"])])
    assert seen == dict(token=False)
    assert json.loads(capsys.readouterr().out)["status"] == inputs.AUDIT_STATUS
