"""Explicit future-only batch/lane changes for a paused game-scheduled BC job.

The original settings and their manifest/contract stay immutable. One small
request is bound to an exact (game, update, network) checkpoint. The worker
commits the phase to latest.json before taking the next optimizer step.
"""
import argparse
from pathlib import Path

from bc_data import fingerprint
from lab_files import read_json, save_json


REQUEST = 'performance-request.json'


def _phase(cp, settings, batch_size, lanes):
    if settings.get('schedule') != 'games-v2':
        raise ValueError('performance phases require a game-scheduled BC job')
    if type(batch_size) is not int or not 1 <= batch_size <= 64 or type(lanes) is not int or not 1 <= lanes <= 8:
        raise ValueError('batch_size must be 1–64 and lanes 1–8')
    cursor, provenance = cp['bc_cursor'], cp['behavior_clone']
    if (cursor['contract'] != fingerprint(settings) or cursor['pending_validation']
            or cursor['games'] != provenance['games_seen'] or cursor['updates'] != provenance['updates']
            or fingerprint(cp['network']) != provenance['network_sha256']):
        raise ValueError('inconsistent checkpoint or pending validation; refusing performance change')
    return dict(after_games=cursor['games'], after_updates=cursor['updates'],
                network_sha256=provenance['network_sha256'], contract=cursor['contract'],
                batch_size=batch_size, lanes=lanes)


def request_change(directory, batch_size, lanes):
    d = Path(directory)
    progress = read_json(d/'progress.json')
    cp = read_json(d/'model/latest.json')
    if (not (d/'pause').is_file() or progress['status'] != 'paused'
            or progress['latest_games'] != cp['bc_cursor']['games'] or progress['games'] != progress['latest_games']):
        raise ValueError('pause at a committed game boundary first')
    request = _phase(cp, read_json(d/'settings.json'), batch_size, lanes)
    if (d/REQUEST).exists() and read_json(d/REQUEST) != request:
        raise FileExistsError('a different performance request already exists')
    save_json(d/REQUEST, request)
    return request


def effective(directory, cp, settings):
    d = Path(directory); path = d/REQUEST
    if path.is_file():
        if cp is None:
            raise ValueError('cannot tune without a committed BC checkpoint')
        requested = read_json(path)
        step = _phase(cp, settings, requested['batch_size'], requested['lanes'])
        if step != requested:
            raise ValueError('stale performance request; game, optimizer cursor or network changed')
        phases = cp['bc_cursor'].setdefault('performance_phases', [])
        if not phases or phases[-1] != step:
            phases.append(step)
            # Network, optimizer file, manifest, seed order and all metrics stay intact.
            save_json(d/'model/latest.json', cp)
        path.unlink()  # crash between publish and unlink replays idempotently
    phases = cp['bc_cursor'].get('performance_phases', []) if cp else []
    phase = phases[-1] if phases else settings
    return {k:phase[k] for k in ('batch_size','lanes')}


if __name__ == '__main__':
    import json
    import lab_experiment as lab
    from lab_server import busy
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--slot', required=True)
    p.add_argument('--batch-size', type=int, required=True)
    p.add_argument('--lanes', type=int, required=True)
    args = p.parse_args()
    root = lab.DATA/'pretrain'
    if busy(root/'worker.lock'):
        p.error('pause the pretraining job first')
    directory = root/'bc'/lab.selection('b_black', 1, args.slot).name
    print(json.dumps(request_change(directory, args.batch_size, args.lanes)))
