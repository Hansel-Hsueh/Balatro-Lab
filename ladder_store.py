"""Foreground caller API (stdlib only; no game/evaluation execution).
Store(source, lab): existing, disjoint private directories. Do not let other
processes modify lab or replace directories during use. inventory() returns
only selected profile, plasma win counts and current run deck/stake/ante.
backup() makes an exclusive opaque .jkr copy plus a manifest (keep private).
start(stake, candidate_bytes) pins model, fresh independent 40 evaluation seeds
and baseline; returns protocol. Use *only* those seeds, once each, no training.
Call after(stake, candidate_sha256) after this exact candidate plays original.
freeze(stake, report) expects {candidate_sha256, stake, back, games:[...]};
each row: seed, candidate_sha256, back, stake, win (0/1), truncated:false,
error:false and az_campaign.finish proof. Supply flags and outcomes directly
from the evaluator, never infer missing flags from absence of logs. Do not
include private game observations. Frozen directory valid ONLY with receipt.json;
contains model, evaluation evidence, and (unless gold) next/model + parent.json.
Train from a separate copy of next/model. Caller attests original play used the
pinned model: vanilla saves count wins but do not authenticate a controller.
Exclusive names fail closed after interruptions; never auto-delete or resume.
"""
import hashlib
import json
import math
from pathlib import Path
import re
import secrets
import stat
import zlib

FILES = ('settings.jkr', '1/meta.jkr', '1/profile.jkr', '1/save.jkr')
LIMIT = 16 << 20


def need(ok, msg):
    if not ok:
        raise ValueError(msg)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def encode(obj):
    return json.dumps(obj, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def safe(p):
    p = Path(p).absolute()
    need('..' not in p.parts, 'parent traversal')
    for q in (*reversed(p.parents), p):
        try:
            st = q.lstat()
        except FileNotFoundError:
            continue
        need(not (stat.S_ISLNK(st.st_mode) or getattr(st, 'st_file_attributes', 0) & 1024), 'linked path')
    return p


def read(p):
    p = safe(p)
    need(p.is_file(), 'expected regular file')
    with p.open('rb') as f:
        b = f.read(LIMIT + 1)
    need(len(b) <= LIMIT, 'oversized input')
    return b


def put(p, b):
    with safe(p).open('xb') as f:
        f.write(b)


# One token at a time, bounded depth/token count. No expressions or calls.
TOKEN = re.compile(r'''\s+|"(?:[^"\\]|\\[\s\S])*"|'(?:[^'\\]|\\[\s\S])*'|[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?|[A-Za-z_]\w*|[][{}=,;]''', re.ASCII)
ESC = dict(zip('abfnrtv', '\a\b\f\n\r\t\v'))


def unquote(tok):
    def sub(m):
        s = m[0][1:]
        if s.isascii() and s.isdigit():
            need(int(s) < 256, 'invalid byte escape')
            return chr(int(s))
        need(s in ESC or s in "\\\"'\n", 'unsupported escape')
        return ESC.get(s, s)
    return re.sub(r'\\(?:[0-9]{1,3}|[\s\S])', sub, tok[1:-1])


def _table(data):
    for mode in (15, -15):
        d = zlib.decompressobj(mode)
        try:
            raw = d.decompress(data, LIMIT + 1)
        except zlib.error:
            continue
        if d.eof and not d.unused_data and len(raw) <= LIMIT:
            break
    else:
        raise ValueError('invalid, oversized or incomplete jkr')
    text = raw.decode('utf8')

    def tokens():
        i = n = 0
        while i < len(text):
            m = TOKEN.match(text, i)
            need(m is not None, 'invalid Lua token')
            t = m[0]
            i = m.end()
            if not t.isspace():
                n += 1
                need(n <= 500000, 'too many tokens')
                yield t
        yield None

    it = tokens()
    t = next(it)

    def pop():
        nonlocal t
        old = t
        need(t is not None, 'unexpected EOF')
        t = next(it)
        return old

    def take(s):
        need(pop() == s, 'unexpected token')

    def value(depth):
        need(depth < 80, 'excess depth')
        x = pop()
        if x == '{':
            out, index = {}, 1
            while t != '}':
                if t == '[':
                    pop()
                    k = value(depth + 1)
                    need(type(k) in (str, int), 'invalid table key')
                    take(']'); take('=')
                elif t and t.isidentifier() and t not in ('true', 'false', 'nil'):
                    k = pop(); take('=')
                else:
                    k = index; index += 1
                need(k not in out, 'duplicate key')
                out[k] = value(depth + 1)
                if t in (',', ';'):
                    pop()
                else:
                    break
            take('}')
            return out
        if x[0] in "\"'":
            return unquote(x)
        if x in ('true', 'false', 'nil'):
            return {'true': True, 'false': False, 'nil': None}[x]
        need(len(x) < 128, 'invalid number')
        if any(c in x for c in '.eE'):
            f = float(x); need(math.isfinite(f), 'invalid number'); return f
        return int(x)

    if t == 'return': pop()
    obj = value(0)
    need(t is None and type(obj) is dict, 'expected single table')
    return obj


def integer(x):
    need(type(x) is int and x >= 0, 'expected unsigned integer')
    return x


def summary(files):
    settings = _table(files['settings.jkr'])
    profile = _table(files['1/profile.jkr'])
    wins = profile['deck_usage'].get('b_plasma', {}).get('wins', {})
    need(type(wins) is dict, 'invalid wins table')
    counts = {}
    for i in range(1, 9):
        need(not (i in wins and str(i) in wins), 'ambiguous stake key')
        counts[str(i)] = integer(wins.get(i, wins.get(str(i), 0)))
    selected = settings['profile']
    need(type(selected) in (int, str) and str(selected) in ('1', '2', '3'), 'unknown profile')
    run = None
    if files['1/save.jkr'] is not None:
        s = _table(files['1/save.jkr']); g = s['GAME']; back = s['BACK']['key']
        need(type(back) is str and re.fullmatch(r'b_[a-z0-9_]{1,64}', back), 'invalid deck')
        run = dict(back=back, stake=integer(g['stake']), ante=integer(g['round_resets']['ante']))
    return dict(profile=str(selected), plasma_wins=counts, run=run)


def capture(src):
    def once():
        return {k: (read(src/k) if safe(src/k).exists() else None) for k in FILES}
    a = once()
    def hashes(files):
        return {k: None if v is None else sha(v) for k, v in files.items()}
    h = hashes(a)
    need(h == hashes(once()), 'save changed during capture')
    need(all(a[k] is not None for k in FILES[:3]), 'missing profile files')
    return a, dict(files=h, inventory=summary(a))


def verdict(p):
    for k in ('before_ante','after_ante','phase0','phase1','cleared_before','cleared_after'):
        integer(p[k])
    for k in ('boss','played','raw_won','run_won','boss_defeated','bones'):
        need(type(p[k]) is bool, 'invalid proof flag')
    for k in ('score','target'):
        x = p[k]; need(type(x) in (int, float) and math.isfinite(x) and x >= 0, 'invalid score')
    nonplay = False
    if 'disabled_boss_clear' in p:
        d = p['disabled_boss_clear']
        nonplay = (not p['played'] and not p['bones'] and type(d) is dict and
                   d.get('captured_native_transition') is True and d.get('blind')=='Violet Vessel' and
                   d.get('card')=='j_luchador' and re.fullmatch(r'sell_joker [0-9]+', str(d.get('action'))) is not None and
                   d.get('target_before')==p['target'] and d.get('target_after')==p['target']/3 and
                   d.get('cleared_blind_chips')==0 and d.get('score_after')==p['score'] and
                   d.get('after_ante')==p['after_ante'] and d.get('phase')=='round_eval' and
                   p['target']/3<=p['score']<p['target'])
        need(nonplay, 'invalid Violet Vessel sale proof')
    valid = (p['before_ante'] == 8 and p['after_ante'] > 8 and p['phase0'] == 1 and p['phase1'] == 4
             and p['boss'] and p['boss_defeated'] and p['cleared_after'] == p['cleared_before']+1 and p['target'] > 0
             and (nonplay or p['played'] and (p['score'] >= p['target'] or p['bones'] and p['score'] >= .25*p['target'])))
    need(valid == p['run_won'] and (not valid or p['raw_won']), 'inconsistent terminal outcome')
    return int(valid)


class Store:
    def __init__(self, source, lab, *, minimum=24):
        need(type(minimum) is int and minimum in (24,28),'unsupported rule version')
        self.minimum=minimum
        self.src, self.lab = safe(source), safe(lab)
        need(self.src.is_dir() and self.lab.is_dir(), 'pass existing directories')
        need(not self.src.is_relative_to(self.lab) and not self.lab.is_relative_to(self.src), 'overlapping roots')

    def inventory(self):
        return capture(self.src)[1]['inventory']

    def _backup(self, directory):
        a, m = capture(self.src)
        safe(directory).mkdir(); (directory/'1').mkdir()
        for k, b in a.items():
            if b is not None: put(directory/k, b)
        put(directory/'manifest.json', encode(m))
        return m

    def backup(self):
        return self._backup(self.lab/'backup')

    def stage(self, n):
        need(type(n) is int and 4 <= n <= 8, 'invalid stake')
        return safe(self.lab/f'stake-{n}')

    def start(self, n, candidate):
        d = self.stage(n)
        need(type(candidate) is bytes and 0 < len(candidate) <= LIMIT, 'invalid model blob')
        parent = None
        if n > 4:
            prev = self.stage(n-1)/'frozen'
            parent = json.loads(read(prev/'next/parent.json'))
            r = read(prev/'receipt.json')
            need(parent == dict(parent_receipt_sha256=sha(r), stake=n, model_sha256=sha(read(prev/'next/model')))
                 and parent['model_sha256'] == json.loads(r)['candidate_sha256'] == sha(read(prev/'model')), 'broken fork')
        archive = self.lab/'failed-attempts'/str(n)/sha(candidate)
        need(not safe(archive).exists(), 'already tested candidate; no drawing another panel')
        d.mkdir()
        baseline = self._backup(d/'before')
        need(baseline['inventory']['profile'] == '1', 'wrong selected profile')
        seeds = set()
        while len(seeds) < 40:
            seeds.add(''.join(secrets.choice('23456789ABCDEFGHJKLMNPQRSTUVWXYZ') for _ in range(8)))
        protocol = dict(stake=n, back='b_plasma', candidate_sha256=sha(candidate), seeds=sorted(seeds),
                        parent=parent, before_sha256=sha(encode(baseline)), source_id=self._source_id())
        put(d/'candidate', candidate); put(d/'protocol.json', encode(protocol))
        return protocol

    def _source_id(self):
        st = safe(self.src).stat()
        return sha(encode([str(self.src), st.st_dev, st.st_ino]))

    def gate_count(self, n, expected=None):
        """Verify the exact pinned input/40 terminal proofs. Read-only; does not grant a pass."""
        d=self.stage(n)
        protocol=json.loads(read(d/'protocol.json')); rep=json.loads(read(d/'gate-result.json'))
        h=sha(read(d/'candidate'))
        need(protocol['source_id']==self._source_id(), 'not the pinned native source')
        for x in (protocol,rep):
            need(x['candidate_sha256']==h and x['stake']==n and x['back']=='b_plasma','wrong formal binding')
        need(expected is None or expected==h,'different live model')
        rows=rep['games'];cohort=protocol['seeds']
        need(len(rows)==len(cohort)==len(set(cohort))==40 and {r['seed'] for r in rows}==set(cohort),'incomplete cohort')
        wins=0
        for r in rows:
            need(r['candidate_sha256']==h and r['back']=='b_plasma' and r['stake']==n and r['truncated'] is False and r['error'] is False,'noncomparable result')
            w=verdict(r['proof']);need(w==integer(r['win']),'unproved win');wins+=w
        return wins

    def authorize_native(self,n,h):
        need(self.gate_count(n,h)>=self.minimum,'formal simulation gate not passed; no native game')
        return True

    def retire_failed(self,n,h):
        """Only call when a materially improved new candidate is ready. Keep every byte and receipt."""
        d=self.stage(n);cnt=self.gate_count(n,h)
        need(cnt<self.minimum and not any((d/k).exists() for k in ('live.json','after','frozen')),'do not retire a passing or played attempt')
        dest=safe(self.lab/'failed-attempts'/str(n)/h);dest.parent.mkdir(exist_ok=True,parents=True)
        need(not dest.exists(),'attempt already archived')
        d.rename(dest);return dest

    def after(self, n, candidate_sha256):
        d = self.stage(n); proto = read(d/'protocol.json'); p = json.loads(proto)
        need(p['source_id'] == self._source_id(), 'live source changed')
        need(candidate_sha256 == p['candidate_sha256'], 'wrong live candidate')
        m = self._backup(d/'after')
        put(d/'live.json', encode(dict(protocol_sha256=sha(proto), candidate_sha256=candidate_sha256, after_sha256=sha(encode(m)))))
        return m['inventory']

    def freeze(self, n, report):
        d = self.stage(n); proto = read(d/'protocol.json'); p = json.loads(proto); model = read(d/'candidate'); h = sha(model)
        def identity(obj):
            need(obj['candidate_sha256'] == h and type(obj['stake']) is int and obj['stake'] == n and obj['back'] == 'b_plasma', 'candidate/deck/stake mismatch')
        identity(p); identity(report)
        rows = report['games']; seeds = p['seeds']
        need(len(rows) == len(seeds) == len(set(seeds)) == 40 and set(seeds) == {r['seed'] for r in rows}, 'incorrect evaluation cohort')
        wins = 0
        for r in rows:
            identity(r)
            need(r['truncated'] is False and r['error'] is False, 'invalid episode')
            w = verdict(r['proof']); need(integer(r['win']) == w, 'unsupported win'); wins += w
        need(wins >= self.minimum, 'insufficient evaluation wins')
        live = json.loads(read(d/'live.json'))
        need(live['protocol_sha256'] == sha(proto) and live['candidate_sha256'] == h, 'incorrect live binding')
        counts = []
        for label, digest in [('before', p['before_sha256']), ('after', live['after_sha256'])]:
            _, m = capture(d/label)
            need(sha(encode(m)) == digest and encode(m) == read(d/label/'manifest.json') and m['inventory']['profile'] == '1', 'incorrect live snapshot')
            counts.append(m['inventory']['plasma_wins'][str(n)])
        need(counts[1] > counts[0], 'no exact-stake plasma win growth')
        evidence = encode(report); need(len(evidence) <= LIMIT, 'oversized report')
        receipt = dict(stake=n, candidate_sha256=h, protocol_sha256=sha(proto), parent=p['parent'],
                       evaluation_sha256=sha(evidence), wins=wins, live_sha256=sha(read(d/'live.json')), counts=counts)
        f = safe(d/'frozen'); f.mkdir(); put(f/'model', model); put(f/'evaluation.json', evidence)
        if n < 8:
            (f/'next').mkdir(); put(f/'next/model', model)
            put(f/'next/parent.json', encode(dict(parent_receipt_sha256=sha(encode(receipt)), stake=n+1, model_sha256=h)))
        put(f/'receipt.json', encode(receipt)); return receipt
