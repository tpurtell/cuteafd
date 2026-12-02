"""Start the approved Ergo numerical continuation from the immutable layer-four frontier."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys

from .fd_guard import RUN, STATE, supervise, unit_teardown

PRODUCER = STATE / 'peers/codex/tasks/ergo192-row-fallback'
REVISION = '731ad969d108e2512dc15a34b8a17356ab2d4465'
IDENTITY = '8430cf9c74c7da6a280b0e1c316eeb1cce696f47d545ba3ea175bf4cbaeaa004'
PARENT = RUN / 'production-stream-v2'
CHILD = RUN / 'production-source-row-v1'
QUALIFICATION = RUN / 'l4e248-native-row-objective-v1/receipt.json'
QUALIFICATION_SHA256 = 'cc89206ccdbeb854204386323a6e7226165d083193b513e7cbcb71e8667afc97'
SLUG = 'ergo192-row-production'


def admitted():
    if socket.gethostname().split('.')[0] != 'maxq' or PRODUCER.resolve() != PRODUCER:
        raise ValueError('expected the exact MaxQ producer checkout')
    def git(*args):
        return subprocess.check_output(['git', '-C', str(PRODUCER), *args], text=True).strip()
    if git('rev-parse', 'HEAD') != REVISION or git('status', '--porcelain', '--untracked-files=no'):
        raise ValueError('reviewed producer checkout differs')
    raw = QUALIFICATION.read_bytes()
    if hashlib.sha256(raw).hexdigest() != QUALIFICATION_SHA256:
        raise ValueError('source-row qualification receipt differs')
    q = json.loads(raw)
    down = q['metrics'][1]
    if (q['passed'] is not True or down['recipe_version'] != 'ergo-routed-k4-native-row-v1'
            or not 0 <= down['heldout_nmse'] <= .01 or not 0 <= down['fallback_calibration_nmse'] <= .01):
        raise ValueError('both qualification gates must pass')
    if CHILD.exists() or CHILD.is_symlink():
        raise ValueError('fresh continuation requires an unused child state path')
    # The producer independently verifies all 131 sealed groups and 51 parent
    # records before it opens the child session. Leave that root empty for it.
    return [str(PRODUCER/'quantization/ergo/run-maxq.sh'), '--parent-root', str(PARENT), '--root', str(CHILD),
            '--remote-checkout', str(PRODUCER)]


def completed():
    attempt = json.loads((CHILD/'attempt.json').read_bytes())
    if (attempt.get('status'), attempt.get('identity_sha256')) != ('closed', IDENTITY):
        raise ValueError('missing closed versioned production attempt')
    subprocess.run([sys.executable, '-P', '-s', '-c',
                    'from ergo.finish import load,validate_completion; from pathlib import Path; import sys; '
                    'p=Path(sys.argv[1]); validate_completion(p,load(p/"identity.json"))', str(CHILD)],
                   env=dict(os.environ, PYTHONPATH=str(PRODUCER/'quantization'), PYTHONDONTWRITEBYTECODE='1'),
                   check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true', help='Check the sealed entry point without starting a child')
    args = parser.parse_args()
    command = admitted()
    if args.check:
        print(json.dumps(dict(command=command, revision=REVISION, identity=IDENTITY, qualification=QUALIFICATION_SHA256)))
        return 0
    return supervise(command, CHILD, RUN/'fd-guard-source-row-v1', unit_policy=unit_teardown(SLUG),
                     validate_success=completed, new_root=True, producer_revision=REVISION,
                     producer_identity=IDENTITY)


if __name__ == '__main__':
    sys.exit(main())
