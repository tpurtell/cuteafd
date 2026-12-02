"""Portable segmented stages on the repo's existing Inkling observation fixture."""
import shutil

import torch

from hy4_flash.storage import Stages
from quantization.inkling2_mul1_colab.bundle import attest_files, seal_manifest
from quantization.inkling2_mul1_colab.reattest import restore_stage
from test_inkling2_storage import observations


def test_segmented_bf16_frontier_recovery(tmp_path):
    identity = {"schema": "inkling2-colab-test-stage", "run": "existing-observation-fixture"}
    stage_name = "boundary-001"
    src = tmp_path / "producer"
    store = Stages(src / "activations", identity)
    x, *_ = observations()
    rows = [
        (0, {"partial": x[:1]}),
        (1, {"partial": x[1:]}),
    ]
    saved = store.write_activations(stage_name, lambda start: iter(rows[start:]), len(rows), segment_batches=1)
    paths = sorted(
        p.relative_to(src).as_posix()
        for p in store.directory(stage_name).iterdir()
        if p.is_file()
    )
    manifest = tmp_path / "transport.json"
    ceiling = 1 << 20
    seal_manifest(src, paths, manifest, identity=identity, generation=1, max_payload_bytes=ceiling)
    dest = tmp_path / "received"
    for name in paths:
        path = dest / name
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src / name, path)
    attest_files(dest, manifest, expected_identity=identity, expected_generation=1, max_payload_bytes=ceiling)
    derived = Stages(tmp_path / "consumer", identity)
    restored = restore_stage(dest, manifest, "activations/" + stage_name, derived,
                             identity=identity, generation=1)
    observed = derived.load(stage_name, checksum=True)
    assert observed == restored
    for index, values in rows:
        payload = derived.read_batch(stage_name, index)["partial"]
        assert payload.dtype == torch.bfloat16
        assert torch.equal(payload.view(torch.uint8), values["partial"].view(torch.uint8))
        remote_entry = saved["entries"][index]
        local_entry = restored["entries"][index]
        assert remote_entry["xxh3_128"] == local_entry["xxh3_128"]
        assert remote_entry["file_identity"] != local_entry["file_identity"]
        src_stat = (dest / "activations" / stage_name / local_entry["filename"]).stat()
        dst_stat = (derived.directory(stage_name) / local_entry["filename"]).stat()
        assert src_stat.st_ino == dst_stat.st_ino  # no extra payload copy


def test_pending_host_attention_uses_one_owned_bf16_bank():
    import pytest
    from quantization.inkling2_mul1_colab.attention_bank import PendingAttentionBank
    x, *_ = observations()
    budget = x.numel()*x.element_size()
    with pytest.raises(ValueError, match="budget"):
        PendingAttentionBank([1,3], width=2, budget_bytes=budget-1)
    bank = PendingAttentionBank([1,3], width=2, budget_bytes=budget)
    assert bank.bytes == budget
    pointer = bank.storage.data_ptr()
    with pytest.raises(ValueError, match="exact corpus order"):
        bank.append(1, x[1:])
    bank.append(0, x[:1])
    with pytest.raises(ValueError, match="incomplete"):
        bank.seal()
    bank.append(1, x[1:])
    bank.seal()
    assert bank.storage.data_ptr() == pointer
    assert torch.equal(bank.read(0).view(torch.uint8),x[:1].view(torch.uint8))
    assert torch.equal(bank.read(1).view(torch.uint8),x[1:].view(torch.uint8))


def test_raptor_pull_ack_restore_and_tamper(tmp_path):
    import json
    from pathlib import Path
    import pytest
    from quantization.inkling2_mul1_colab import activation_transfer as transfer
    from quantization.inkling2_mul1_colab.source_manifest import canonical, sha

    identity = {"run": "existing-observation-fixture"}
    run_hash = sha(canonical(identity))
    vm = tmp_path / "vm"
    store = Stages(vm / "activations", identity)
    x, *_ = observations()
    rows = [(0, {"partial": x[:1]}), (1, {"partial": x[1:]})]
    stage = "boundary-000"
    store.write_activations(stage, lambda start: iter(rows[start:]), len(rows), segment_batches=1)
    transfer.real_directory(vm / "handoff")
    desc = vm / "handoff" / (stage + ".json")
    files = {stage + "/" + r["filename"] for r in store.load(stage)["entries"]} | {stage + "/manifest.json"}
    seal_manifest(store.root, files, desc, identity=identity, generation=stage, max_payload_bytes=1 << 20)

    class LocalSession:
        def transfer(self, command, src, dst):
            if command == "download":
                shutil.copyfile(vm / Path(src).relative_to(transfer.REMOTE), dst)
            else:
                shutil.copyfile(src, vm / Path(dst).relative_to(transfer.REMOTE))

    session = LocalSession()
    sealed = sha(desc.read_bytes())
    backing = tmp_path / "raptor"
    ack = transfer.receive_stage(session, backing, run_hash, stage, sealed)
    assert json.loads(ack.read_bytes())["manifest_sha256"] == sealed
    assert (vm / "handoff" / (stage + ".ack.json")).read_bytes() == ack.read_bytes()
    producer = transfer.Producer(vm, identity)
    assert producer.save(store, stage)["run_sha256"] == run_hash
    transfer.prune_obsolete(backing, run_hash, stage)
    dest = tmp_path / "restored"
    transfer.real_directory(vm / "handoff" / "restores" / stage / "data" / stage)
    transfer.return_stage(session, backing, run_hash, stage)
    recovered = Stages(dest, identity)
    producer.restore(recovered, stage)
    assert torch.equal(recovered.read_batch(stage, 1)["partial"].view(torch.uint8), x[1:].view(torch.uint8))
    payload = next((backing / run_hash / stage / "data" / stage).glob("segment-*.bin"))
    with payload.open("ab") as stream:
        stream.write(b"changed")
    with pytest.raises(ValueError, match="changed"):
        transfer.return_stage(session, backing, run_hash, stage)
    with pytest.raises(ValueError, match="stage"):
        transfer.receive_stage(session, backing, run_hash, "../unauthorized", sealed)


def test_completed_group_and_activation_resume_without_hf_credentials_on_vm(tmp_path):
    from pathlib import Path
    import json
    import pytest
    from kimi_k3.uniform_k2.storage import commit_safetensors
    from quantization.inkling2_mul1_colab import activation_transfer as transfer
    from quantization.inkling2_mul1_colab import weight_transfer as weight
    from quantization.inkling2_mul1_colab.private_staging import PrivateStage
    from quantization.inkling2_mul1_colab.resume import run_plan
    from quantization.inkling2_mul1_colab.source_manifest import canonical, sha
    from test_inkling2_colab_private_staging import FakeTransport

    repo = "fixture/approved-placeholder"
    identity = {"engine": "existing-observation-fixture", "codebook": "mul1", "private_destination":{"repo":repo}}
    run_hash = sha(canonical(identity))
    vm = tmp_path / "vm"
    control = transfer.real_directory(vm / "handoff")
    store = Stages(vm / "activations", identity)
    x, *_ = observations()
    rows = [(0, {"partial": x})]
    backing = tmp_path / "backing"
    root = backing / run_hash
    hub = FakeTransport()
    host_output = transfer.real_directory(root / "output")
    stager = PrivateStage(hub, repo, identity, root/"private", host_output,
                          initial_commit=hub.sha, confirmed_private=True)

    class LocalSession:
        def transfer(self, cmd, src, dst):
            if cmd == "download":
                shutil.copyfile(vm / Path(src).relative_to(transfer.REMOTE), dst)
            else:
                shutil.copyfile(src, vm / Path(dst).relative_to(transfer.REMOTE))
    session = LocalSession()

    def send_stage(name):
        store.write_activations(name, lambda start: iter(rows[start:]), len(rows))
        files = {name + "/" + r["filename"] for r in store.load(name)["entries"]} | {name+"/manifest.json"}
        descriptor = control / (name+".json")
        seal_manifest(store.root, files, descriptor, identity=identity, generation=name, max_payload_bytes=1<<20)
        transfer.receive_stage(session, backing, run_hash, name, sha(descriptor.read_bytes()))

    send_stage("boundary-000")
    send_stage("boundary-001")
    assert run_plan(backing, run_hash, stager)["frontier"]["next_layer"] == 0

    label = "layer-000"
    name = "shared-layer-000-0001.safetensors"
    output = transfer.real_directory(vm/"output")
    path = output/name
    receipt = commit_safetensors(path, {"partial":x}, hash_algorithm="sha256")
    receipt.update(identity={"producer":identity,"group":label,"kind":"shared"}, tensors=["partial"])
    metrics = canonical([])+b"\n"
    (control/(label+".metrics.json")).write_bytes(metrics)
    group = {"complete":True, "metrics_sha256":sha(metrics),
             "specs":{"shared":{"partial":["BF16",list(x.shape)]}},
             "shards":[{"filename":name,"kind":"shared","names":["partial"],"receipt":receipt}]}
    raw = canonical(group)+b"\n"
    (control/(label+".group.json")).write_bytes(raw)
    def pull(_session, _label, file, dest, size):
        shutil.copyfile(output/file, dest)
    weight.receive_group(session, backing, run_hash, label, sha(raw), stager, pull=pull)
    assert hub.commits == 1
    assert (host_output/name).read_bytes() == path.read_bytes()
    resumed = run_plan(backing, run_hash, stager)
    assert resumed["frontier"] == {"next_layer":1,"partial":"boundary-001","blocks":["boundary-000"]}
    assert set(resumed["stages"]) == {"boundary-000","boundary-001"} and set(resumed["groups"]) == {label}
    # Re-delivery after a lost VM-side ACK reuses the committed HF group.
    (control/(label+".private-ack.json")).unlink()
    weight.receive_group(session, backing, run_hash, label, sha(raw), stager, pull=pull)
    assert hub.commits == 1
    assert json.loads((control/(label+".private-ack.json")).read_text()) == resumed["groups"][label]["ack"]
    (root/"boundary-001/ack.json").unlink()
    with pytest.raises(ValueError, match="lacks its earlier verified activation"):
        run_plan(backing, run_hash, stager)
