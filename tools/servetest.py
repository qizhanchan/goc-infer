"""servetest.py URL: checks a running `goc-infer serve`: that reusing the cache
does not change replies, that seeds repeat, that hanging up ends the work."""
import json, sys, threading, time, urllib.request, http.client
U = sys.argv[1].rstrip('/'); H = U.split('//')[1]; bad = 0
def post(path, d, raw=False):
    r = urllib.request.urlopen(urllib.request.Request(U + path, json.dumps(d).encode(), {'Content-Type': 'application/json'}), timeout=600)
    return r.read().decode() if raw else json.load(r)
def ask(ms, **k): return post('/v1/chat/completions', dict(messages=ms, reasoning_effort='none', **k))
def ok(what, c, more=''):
    global bad; bad += not c; print('ok  ' if c else 'FAIL', what, more, flush=True)
def u(x): return dict(role='user', content=x)
def text(r): return r['choices'][0]['message']['content']
def all_(r): m = r['choices'][0]['message']; return (m.get('reasoning_content') or '') + '|' + (m['content'] or '')
G = dict(temperature=0, max_tokens=60)
long = 'Here is a list of words: ' + ' '.join(f'word{i}' for i in range(300)) + '. '
a = ask([u(long + 'Name three of them.')], **G)
ms = [u(long + 'Name three of them.'), dict(role='assistant', content=text(a)), u('Repeat your last answer, word for word.')]
warm = ask(ms, **G); again = ask(ms, **G)
ask([u('Something else entirely.')], **G)
cold = ask(ms, **G)
c = [x['usage']['prompt_tokens_details']['cached_tokens'] for x in (warm, again, cold)]
ok('a second turn reuses the cache', c[0] > 600 and c[1] > c[0] and c[2] < c[0] / 2, c)
# Batches of other sizes round differently, which can turn a close choice late in a reply; `goc-infer cachetest` compares the numbers.
ok('and replies as without it, at least at first', all_(warm)[:20] == all_(again)[:20] == all_(cold)[:20], repr(all_(warm))[:60])
S = dict(temperature=1, max_tokens=40)
x, y, z = (all_(ask([u('Tell a story.')], seed=s, **S)) for s in (1, 1, 2))
ok('a seed repeats, another differs', x == y != z)
s = post('/v1/chat/completions', dict(messages=[u('Tell a story.')], reasoning_effort='none', seed=1, stream=True, **S), raw=True)
d = [json.loads(l[6:]) for l in s.split('\n') if l.startswith('data: {')]
ok('a stream says the same', '|'.join(''.join(e['choices'][0]['delta'].get(k) or '' for e in d) for k in ('reasoning_content', 'content')) == x and s.endswith('data: [DONE]\n\n'))
r = ask([u('Count from 1 to 30, separated by commas.')], stop=['7'], temperature=0, max_tokens=80)
ok('a stop string stops', '7' not in text(r) and r['choices'][0]['finish_reason'] == 'stop', repr(text(r))[-20:])
out = [None] * 4
def one(i): out[i] = text(ask([u(f'What is {i} plus {i}? Answer with a number.')], temperature=0, max_tokens=120))
t = [threading.Thread(target=one, args=(i,)) for i in range(4)]; [i.start() for i in t]; [i.join() for i in t]
ok('calls at the same time all get their reply', all(str(2 * i) in out[i] for i in range(4)), out)
h = http.client.HTTPConnection(H); h.request('POST', '/v1/chat/completions', json.dumps(dict(messages=[u('Write a very long novel.')], stream=True, max_tokens=4000)))
f = h.getresponse(); f.read(300); f.close(); h.close(); t0 = time.time()
ask([u('Hi')], temperature=0, max_tokens=1); dt = time.time() - t0
ok('hanging up ends a reply', dt < 3, f'{dt:.2f} s')
sys.exit(bad > 0)
