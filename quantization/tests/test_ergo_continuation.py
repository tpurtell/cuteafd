"""Read-only inheritance and prospective recipe seals over the existing transfer fixture."""
from contextlib import contextmanager
from copy import deepcopy
import csv
from io import BytesIO
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ergo import finish, run, transfer as t
from hy4_flash.storage import Stages
from kimi_k3.uniform_k2.storage import assemble_shard, atomic_json, read_header
from test_ergo_finish import k4
from test_ergo_transfer import SOURCE, writer


LABEL = 'layer-004-experts-248-256'


def measurements():
    rows = [dict(k4(), module=f'layers.4.feed_forward.experts.{e}.{leaf}', recipe_version=t.ORDINARY,
                 prior_group_sha256=t.CONTINUATION['prior_group_sha256'])
            for e in range(248, 256) for leaf in ('up_proj', 'down_proj')]
    rows[1].update(recipe_version=t.FALLBACK, fallback_row_index=1342, ordinary_source_row_nmse=.25,
                   native_row_energy=2., calibration_reference=3., coefficient=1.5, diagonal_before=.25,
                   diagonal_after=1.75, ordinary_heldout_error=218076.9625251331,
                   ordinary_heldout_energy=2471827.2069308017, heldout_reference_energy=2471827.2069308017, fallback_calibration_rows=1017,
                   fallback_calibration_error=1., fallback_calibration_energy=200., fallback_calibration_nmse=.005)
    return rows


@pytest.mark.parametrize('key,value', [
    ('fallback_row_index', 4096), ('ordinary_heldout_error', 0), ('ordinary_heldout_energy', float('inf')),
    ('fallback_calibration_energy', 1), ('fallback_calibration_rows', 0), ('heldout_nmse', .02),
    ('calibration_reference', 0), ('coefficient', .5), ('diagonal_after', .25),
    ('ordinary_source_row_nmse', float('nan')), ('prior_group_sha256', '0' * 64),
    ('recipe_version', 'unknown'),
])
def test_rejects_inconsistent_fallback_measurements(key, value):
    rows = measurements()
    t.expert_recipes(LABEL, rows)
    rows[1][key] = value
    with pytest.raises(ValueError):
        t.expert_recipes(LABEL, rows)


def test_frozen_stage_cannot_be_overwritten_or_retired(tmp_path):
    import safetensors.torch
    parent = tmp_path / 'old'
    old = Stages(parent / 'stages', t.PARENT_KEY)
    name = 'boundary-004-heldout'
    with safetensors.torch.safe_open(SOURCE, framework='pt') as f:
        tensor = f.get_tensor('model.language_model.norm.weight')
    old.write_batches(name, [(0, {'state': tensor})])
    path = parent / 'stages' / name / 'manifest.json'
    raw = path.read_bytes()
    stages = run.ContinuationStages(tmp_path / 'child', 'child-digest', parent, [str(path.relative_to(parent))])
    assert stages.write_activations(name, None, 1)['identity'] == t.PARENT_KEY
    for write in (lambda: stages.write_batches(name, []), lambda: stages.commit(name, [])):
        with pytest.raises(ValueError, match='frozen'):
            write()
    child = 'boundary-005-heldout'
    stages.write_batches(child, [(0, {'state': tensor})])
    stages.retire(name, child)
    assert path.read_bytes() == raw and not stages.directory(child).exists()
    assert stages.read_batch(name, 0)['state'].equal(tensor)


def test_continuation_receiver_seals_recipes_and_preserves_parent(tmp_path, monkeypatch):
    old, label = writer(tmp_path)
    old.identity['code'] = {'quantization/ergo/experts.py': 'old'}
    original = t.manifest_for(old, label)
    old_key = t.digest(old.identity)
    root = tmp_path / 'received'

    def push(manifest, data):
        stream = BytesIO()
        t.send(stream, manifest)
        stream.write(data)
        stream.seek(0)
        reply = BytesIO()
        t.receive(root, stream, reply)
        reply.seek(0)
        t.read(reply)
        return t.read(reply)

    push(original, b''.join((old.output / s['filename']).read_bytes() for s in original['group']['shards']))
    monkeypatch.setattr(t, 'PARENT_WRITER', old_key)
    monkeypatch.setattr(t, 'LAST_PARENT_GROUP', label)
    monkeypatch.setattr(t, 'PARENT_GROUPS', {label})
    monkeypatch.setitem(t.CONTINUATION, 'prior_group_sha256', t.digest(original))
    monkeypatch.setitem(t.CONTINUATION, 'parent_manifests_sha256', t.digest({label: t.digest(original)}))
    assert t.receiver_prefix(root) == {label: t.digest(original)}
    old_files = {p: p.read_bytes() for p in (root / old_key / label).iterdir()}

    identity = dict(old.identity, continuation=t.CONTINUATION, code={'quantization/ergo/experts.py': 'new',
                    'quantization/ergo/row_objective.py': 'added', 'quantization/ergo/finish.py': 'added'})
    evidence = t.expert_recipes(LABEL, measurements())
    refs = {m['module'] + '.' + suffix: (SOURCE, 'model.language_model.norm.weight') for m in evidence
            for suffix in ('trellis', 'suh', 'svh', 'mul1')}
    path = old.output / ('shared-' + LABEL + '-0001.safetensors')
    receipt = assemble_shard(refs, path)
    receipt.update(identity=dict(producer=identity, group=LABEL, kind='shared'), tensors=sorted(refs))
    hdr, _ = read_header(path)
    group = dict(complete=True, expert_recipes=evidence,
                 shards=[dict(filename=path.name, names=list(refs), kind='shared', receipt=receipt)],
                 specs={'shared': {n: [hdr[n]['dtype'], hdr[n]['shape']] for n in refs}},
                 sizes={'shared': {n: hdr[n]['data_offsets'][1] - hdr[n]['data_offsets'][0] for n in refs}})
    m = dict(schema='cuteafd-ergo-sealed-group-v2', group=group, label=LABEL, identity=identity, source_oids={})
    assert push(m, path.read_bytes())['expert_recipes'] == evidence
    child = root / t.digest(identity) / LABEL
    assert t.verified(child, m)['manifest'] == t.digest(m)
    # Restore from the actual receiver and request its original manifest for
    # each group, including after interruption between restore and state commit.
    @contextmanager
    def local_remote(action, checkout, directory):
        reply = BytesIO()
        if action == 'inspect':
            received = run.read(directory / 'group.json')
            t.verified(directory, received)
            t.send(reply, received)
            reply.seek(0)
            yield None, reply
        else:
            assert action == 'fetch'

            class Request(BytesIO):
                def close(self):
                    if not self.closed:
                        self.seek(0)
                        t.fetch(directory, self, reply)
                        reply.seek(0)
                    super().close()

            yield Request(), reply

    monkeypatch.setattr(t, 'remote', local_remote)
    output = tmp_path / 'adopted'
    output.mkdir()
    dest = SimpleNamespace(identity=identity, output=output, state_path=output / 'state.json',
                           prefix_seals={label: t.digest(original)}, state={'groups': {}})
    for source in (original, m):
        dest.state['groups'][source['label']] = deepcopy(source['group'])
    t.restore_groups(dest, remote_checkout=tmp_path, remote_root=root)
    t.restore_groups(dest, remote_checkout=tmp_path, remote_root=root)
    files = {}
    for source in (original, m):
        for item in source['group']['shards']:
            name, receipt = item['filename'], item['receipt']
            restored = run.read(output / (name + '.receipt.json'))
            assert restored['restored_from'] == dict(group_manifest_sha256=t.digest(source),
                                                     producer_receipt_sha256=t.digest(receipt))
            assert run.sha256_file(output / name) == receipt['sha256']
            files[name] = dict(sha256=receipt['sha256'], hub_oid=receipt['sha256'], bytes=receipt['file_identity']['bytes'])
    revision = dict(repo_id=t.TARGET_REPO, revision='b' * 40, manifest_sha256=t.manifest_digest(files))
    publication = dict(revision, schema='cuteafd-ergo-publication-complete-v1', status='passed',
                       identity=identity, files=files)
    handoff = dict(schema='cuteafd-ergo-handoff-complete-v2', status='passed', one_fabric_copy_per_file=True,
                   identity=revision)
    tampered = deepcopy(m)
    tampered['group']['expert_recipes'][1]['prior_group_sha256'] = '0' * 64
    with pytest.raises(ValueError, match='parent group seal'):
        t.validate_manifest(tampered)
    old_ack = t.verified(child, m)
    atomic_json(child / 'ack.json', dict(old_ack, expert_recipes=[]))
    with pytest.raises(ValueError, match='differs'):
        t.verified(child, m)
    atomic_json(child / 'ack.json', old_ack)
    t.clean_groups(root, publication, handoff)
    assert not (child / path.name).exists()
    assert {p: p.read_bytes() for p in old_files} == old_files


def test_published_csv_identifies_original_recipe_without_changing_gate(tmp_path, monkeypatch):
    prior = 'layer-001-experts-000-008'
    seals = {prior: t.CONTINUATION['prior_group_sha256']}
    monkeypatch.setattr(t, 'PARENT_GROUPS', {prior})
    monkeypatch.setattr(t, 'LAST_PARENT_GROUP', prior)
    monkeypatch.setitem(t.CONTINUATION, 'parent_manifests_sha256', t.digest(seals))
    identity = dict(continuation=t.CONTINUATION, dataset=dict(repo_id=finish.V3_PANEL.repo_id,
                    revision=finish.V3_PANEL.revision), component_order=list(finish.V3_PANEL.components),
                    components={k: dict(tokens=1) for k in finish.V3_PANEL.components})
    original = k4()
    members = finish.assets(tmp_path, [original, measurements()[1]], {'indexed_payload_bytes':
                            dict.fromkeys(('original', 'k8-compact', 'k6-compact'), 1)}, identity,
                            prefix_seals=seals)
    with members['per-module-errors.csv'].open() as f:
        inherited, corrected = csv.DictReader(f)
    assert 'recipe_version' not in original
    assert inherited['recipe_version'] == t.ORDINARY and inherited['original_group_sha256'] == seals[prior]
    assert corrected['recipe_version'] == t.FALLBACK and corrected['prior_group_sha256'] == seals[prior]
