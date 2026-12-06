#!/usr/bin/env python3

import argparse
import csv
import hashlib
import json
import math
import re
import sqlite3
import time
import zlib
from concurrent.futures import ProcessPoolExecutor
from itertools import islice
from collections import Counter
from pathlib import Path
from urllib.parse import unquote, urlsplit

import numpy as np
import pandas as pd
from text_utils import Normalizer, position_features, word_positions

VERSION = 1
IDS = {'QueryId', 'DocumentId', 'ObjectId', 'Label'}


def dump(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding='utf-8')


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def paths(args):
    root = args.data_dir.resolve()
    docs = args.docs or root / 'vkmarco-docs.tsv'
    qfiles = args.queries or sorted(root.glob('*queries*.tsv'))
    qrels = args.qrels or sorted(root.glob('*qrels*.tsv'))
    if len(qrels) != 1 or not qfiles:
        raise ValueError('Specify --queries FILE [FILE ...] and exactly one --qrels FILE from the FINAL competition. Run --inspect first.')
    files = [Path(docs), *map(Path, qfiles), Path(qrels[0]), root / 'objects.csv']
    if any(not p.is_file() for p in files):
        raise FileNotFoundError(f'Missing files: {[str(p) for p in files if not p.is_file()]}')
    return files


def manifest(args):
    files = paths(args)
    return {'version': VERSION, 'sources': [
        {'path': str(p.resolve()), 'bytes': p.stat().st_size, 'mtime_ns': p.stat().st_mtime_ns,
         'sha256': sha(p) if p != files[0] else None} for p in files],
        'code': {n: sha(Path(__file__).parent / n) for n in ('solution.py', 'text_utils.py', 'neural.py')}}


def load_inputs(args):
    docs, *rest = paths(args)
    qfiles, qrel, objects = rest[:-2], rest[-2], rest[-1]
    queries = {}
    for p in qfiles:
        with p.open(encoding='utf-8-sig') as f:
            for i, line in enumerate(f, 1):
                qid, text = line.rstrip('\r\n').split('\t', 1)
                if i == 1 and qid.lower() in ('queryid', 'query_id', 'qid'):
                    continue
                if qid in queries and queries[qid] != text:
                    raise ValueError(f'Conflicting query text for {qid} in {p}')
                queries[qid] = text
    records = []
    with qrel.open(encoding='utf-8-sig') as f:
        for i, line in enumerate(f, 1):
            v = line.split()
            if not v:
                continue
            if len(v) == 4:
                qid, _, did, label = v
            elif len(v) == 3:
                qid, did, label = v
            else:
                raise ValueError(f'Expected qid [0] docid label, {qrel}:{i}')
            records.append((qid, did, int(label)))
    train = pd.DataFrame(records, columns=['QueryId', 'DocumentId', 'Label'])
    if train.empty or not train.Label.isin([0, 1, 2, 3]).all():
        raise ValueError('Empty qrels or labels outside 0..3')
    if train.duplicated(['QueryId', 'DocumentId']).any():
        raise ValueError('Repeated query-document pairs in qrels')
    train = train.sort_values(['QueryId', 'DocumentId'], kind='stable').reset_index(drop=True)
    train['ObjectId'] = np.arange(len(train), dtype=np.int64)
    test = pd.read_csv(objects, dtype={'QueryId': str, 'DocumentId': str})
    if not {'ObjectId', 'QueryId', 'DocumentId'} <= set(test):
        raise ValueError('objects.csv must contain ObjectId, QueryId, DocumentId')
    test = test[['ObjectId', 'QueryId', 'DocumentId']].copy()
    test['ObjectId'] = pd.to_numeric(test.ObjectId, errors='raise').astype(np.int64)
    if test.empty or test.ObjectId.duplicated().any() or test.isna().any().any():
        raise ValueError('Empty objects.csv, duplicate ObjectId or missing IDs')
    overlap = set(train.QueryId) & set(test.QueryId)
    missing = (set(train.QueryId) | set(test.QueryId)) - queries.keys()
    if overlap or missing:
        raise ValueError(f'Train/test query ID overlap: {list(overlap)[:5]}; missing texts: {list(missing)[:5]}')
    return docs, queries, train, test


def check_cache(args):
    root = args.cache_dir
    if not (root / 'ready.json').is_file():
        raise FileNotFoundError('Run --prepare first; cache is missing or incomplete.')
    if read_json(root / 'ready.json')['manifest'] != manifest(args):
        raise ValueError('Data or feature code changed. Use a new --cache_dir and run --prepare again.')
    return root


def document(db, did):
    row = db.execute('SELECT payload FROM docs WHERE id=?', (str(did),)).fetchone()
    if row is None:
        raise ValueError(f'Candidate document missing in corpus: {did}')
    return json.loads(zlib.decompress(row[0]))


def bm25(tf, length, avg, idf, k=1.2, b=.75):
    tf = np.asarray(tf, dtype=np.float64)
    return float(np.sum(idf * (k + 1) * tf / (tf + k * (1 - b + b * length / max(avg, 1e-9)))))


def best_passage(tokens, terms, idf):
    """Fixed 120-word windows, stride 60; scores use document-frequency IDF."""
    if not tokens:
        return 0., 0., 0
    best = (-1., 0., 0)
    for start in range(0, len(tokens), 60):
        window = tokens[start:start + 120]
        counts = Counter(window)
        tf = np.array([counts[t] for t in terms])
        score = bm25(tf, len(window), 120, idf)
        if score > best[0]:
            best = score, float(np.sum(idf[tf > 0]) / max(idf.sum(), 1e-9)), start
        if start + 120 >= len(tokens):
            break
    return best


def char_overlap(a, b):
    def grams(s):
        s = ' '.join(s.lower().replace('ё', 'е').split())
        return {s[i:i+3] for i in range(max(1, len(s)-2))} if s else set()
    a, b = grams(a), grams(b)
    return len(a & b) / max(1, len(a | b))


def pair_features(qtext, qt, terms, doc, stats):
    url, title, body, tt, bt = doc
    idf = np.array([stats['idf'].get(t, stats['unseen_idf']) for t in terms])
    tp, bp = word_positions(tt, set(terms)), word_positions(bt, set(terms))
    tf = np.array([len(tp[t]) for t in terms], dtype=float)
    bf = np.array([len(bp[t]) for t in terms], dtype=float)
    tw, tphrase = position_features(qt, terms, tp)
    bw, bphrase = position_features(qt, terms, bp)
    f = {'query_len': len(qt), 'query_unique': len(terms),
         'title_len': len(tt), 'body_len': len(bt), 'title_window': tw,
         'body_window': bw, 'title_phrase': tphrase, 'body_phrase': bphrase}
    for field, counts, length, avg in [('title', tf, len(tt), stats['avg_title']),
                                       ('body', bf, len(bt), stats['avg_body'])]:
        f[field + '_coverage'] = np.count_nonzero(counts) / max(1, len(terms))
        f[field + '_idf_coverage'] = float(idf[counts > 0].sum() / max(idf.sum(), 1e-9))
        f[field + '_tfidf'] = float(np.sum(np.log1p(counts) * idf))
        f[field + '_max_tf'] = float(max(counts, default=0))
        for k in (.6, 1.2, 2.):
            for b in (.3, .75):
                f[f'{field}_bm25_k{k}_b{b}'] = bm25(counts, length, avg, idf, k, b)
    tn = tf / (.7 + .3 * len(tt) / stats['avg_title'])
    bn = bf / (.25 + .75 * len(bt) / stats['avg_body'])
    for w in (.5, 1., 2., 4.):
        combined = w * tn + bn
        for k in (.6, 1.2, 2.):
            f[f'bm25f_w{w}_k{k}'] = float(np.sum(idf * (k+1) * combined / (combined+k)))
    f['coverage'] = float(idf[tf + bf > 0].sum() / max(idf.sum(), 1e-9))
    f['field_mix'] = .5 * f['title_bm25_k1.2_b0.3'] + f['body_bm25_k1.2_b0.75']
    ps, pc, start = best_passage(bt, terms, idf)
    f.update(passage_bm25=ps, passage_coverage=pc, passage_position=start / max(1, len(bt)))
    for name, toks in [('title', tt), ('body', bt)]:
        pairs = set(zip(toks, toks[1:]))
        qp = list(zip(qt, qt[1:]))
        f[name+'_bigram_coverage'] = sum(x in pairs for x in qp) / max(1, len(qp))
    f['title_char_jaccard'] = char_overlap(qtext, title)
    plain = ' '.join(qtext.lower().split())
    f['raw_title_phrase'] = float(bool(plain) and plain in title.lower())
    try:
        parsed = urlsplit(url if '://' in url else 'https://' + url)
    except ValueError:
        parsed = urlsplit('https://invalid.local/')
    urlwords = set(re.findall(r'\w+', unquote(parsed.netloc + parsed.path).lower()))
    qwords = set(re.findall(r'\w+', qtext.lower()))
    f['url_coverage'] = len(qwords & urlwords) / max(1, len(qwords))
    f['url_depth'] = parsed.path.count('/')
    f['url_len'] = len(url)
    return f


def contextual_features(frame):
    for col in ['field_mix', 'bm25f_w1.0_k1.2', 'passage_bm25']:
        groups = frame.groupby('QueryId', sort=False)[col]
        low, high = groups.transform('min'), groups.transform('max')
        frame[col+'_norm'] = (frame[col] - low) / (high - low).clip(lower=1e-9)
    frame['hw2_score'] = (frame.field_mix_norm + .4 * frame.title_window + frame.body_window
                          + frame.title_phrase + .05 * frame.body_phrase + .05 * frame.coverage)
    return frame


def init_corpus_worker(terms, candidates):
    global WORK_NORMALIZER, WORK_TERMS, WORK_CANDIDATES
    WORK_NORMALIZER = Normalizer()
    WORK_TERMS, WORK_CANDIDATES = terms, candidates


def corpus_chunk(lines):
    result = []
    for number, line in lines:
        v = line.rstrip('\r\n').split('\t', 3)
        if number == 1 and v[0].lower() in ('documentid', 'docid', 'id'):
            raise ValueError('Corpus must be headerless: DocumentId<TAB>URL<TAB>Title<TAB>Body')
        v += [''] * (4 - len(v))
        did, url, title, body = v
        tt, bt = WORK_NORMALIZER.tokens(title), WORK_NORMALIZER.tokens(body)
        matched = WORK_TERMS.intersection(tt) | WORK_TERMS.intersection(bt)
        payload = None
        if did in WORK_CANDIDATES:
            payload = zlib.compress(json.dumps([url, title, body, tt, bt], ensure_ascii=False).encode(), 1)
        result.append((did, len(tt), len(bt), matched, payload))
    return result


def corpus_batches(source, workers, terms, candidates):
    lines = enumerate(source, 1)
    if workers == 1:
        init_corpus_worker(terms, candidates)
        while block := list(islice(lines, 128)):
            yield corpus_chunk(block)
    else:
        with ProcessPoolExecutor(max_workers=workers, initializer=init_corpus_worker,
                                 initargs=(terms, candidates)) as pool:
            while True:
                batches = [list(islice(lines, 128)) for _ in range(2*workers)]
                batches = [b for b in batches if b]
                if not batches:
                    break
                yield from pool.map(corpus_chunk, batches)

def prepare(args):
    start = time.perf_counter()
    docs, queries, train, test = load_inputs(args)
    root = args.cache_dir
    root.mkdir(parents=True, exist_ok=True)
    if (root / 'ready.json').exists():
        check_cache(args)
        print('Feature cache already complete. Reusing it.')
        return
    if (root / 'docs.sqlite').exists():
        raise ValueError('Incomplete cache exists. Use a fresh --cache_dir (do not mix partial results).')
    initial_manifest = manifest(args)
    ids = set(train.DocumentId) | set(test.DocumentId)
    normalizer = Normalizer()
    qtokens = {q: normalizer.tokens(queries[q]) for q in set(train.QueryId) | set(test.QueryId)}
    all_terms = set(t for ts in qtokens.values() for t in ts)
    db = sqlite3.connect(root / 'docs.sqlite')
    db.execute('CREATE TABLE docs (id TEXT PRIMARY KEY, payload BLOB)')
    df = Counter()
    totals = [0, 0]
    seen, found = set(), set()
    processed = 0
    next_log = 5000
    with docs.open(encoding='utf-8-sig') as source:
        for chunk in corpus_batches(source, args.workers, all_terms, ids):
            for did, title_len, body_len, matched, payload in chunk:
                if not did or did in seen:
                    raise ValueError(f'Duplicate/empty corpus DocumentId: {did}')
                seen.add(did)
                totals[0] += title_len
                totals[1] += body_len
                df.update(matched)
                if payload is not None:
                    db.execute('INSERT INTO docs VALUES (?,?)', (did, payload))
                    found.add(did)
                processed += 1
            if processed >= next_log:
                db.commit()
                elapsed = time.perf_counter() - start
                print(f'Corpus {processed:,} docs; {elapsed/60:.1f} min; {processed/elapsed:.1f} docs/s', flush=True)
                next_log += 5000
    db.commit()
    if ids - found:
        raise ValueError(f'Missing {len(ids-found)} candidate documents: {list(ids-found)[:5]}')
    n_docs = len(seen)
    if not n_docs:
        raise ValueError('Empty corpus')
    stats = {'n_docs': n_docs, 'avg_title': totals[0] / n_docs or 1.,
             'avg_body': totals[1] / n_docs or 1.,
             'idf': {t: math.log1p((n_docs - df[t] + .5)/(df[t]+.5)) for t in all_terms},
             'unseen_idf': math.log1p((n_docs+.5)/.5)}
    dump(root/'stats.json', stats)
    dump(root/'queries.json', queries)
    for name, frame in [('train', train), ('test', test)]:
        values, columns = None, None
        for i, row in enumerate(frame.itertuples(index=False)):
            qt = qtokens[row.QueryId]
            row_features = pair_features(queries[row.QueryId], qt, sorted(set(qt)), document(db, row.DocumentId), stats)
            if values is None:
                columns = list(row_features)
                values = np.empty((len(frame),len(columns)),dtype=np.float32)
            values[i] = [row_features[c] for c in columns]
            if (i+1) % 10000 == 0:
                print(f'{name} features: {i+1:,}/{len(frame):,}', flush=True)
        features = pd.DataFrame(values, index=frame.index, columns=columns)
        output = contextual_features(pd.concat([frame, features], axis=1))
        output.to_pickle(root/f'{name}.pkl')
    db.close()
    if manifest(args) != initial_manifest:
        raise ValueError('Input files changed while building cache. Rebuild in a new directory.')
    dump(root/'ready.json', {'manifest': initial_manifest, 'elapsed_seconds': time.perf_counter()-start,
                            'train_pairs': len(train), 'test_pairs': len(test), 'n_docs': n_docs})
    print(f'Prepared {len(train):,} training and {len(test):,} test pairs in {time.perf_counter()-start:.1f} s')


class Metric:
    def __init__(self, frame):
        self.labels = frame.Label.to_numpy(dtype=float)
        self.tie = frame.ObjectId.to_numpy(dtype=np.int64)
        self.codes, self.keys = pd.factorize(frame.QueryId, sort=False)
        self.n = len(self.keys)
        counts = np.bincount(self.codes)
        self.positions = np.arange(len(frame)) - np.repeat(np.cumsum(counts)-counts, counts)
        self.ideal = self.dcg(self.labels)
        self.zero_ideal = int(np.sum(self.ideal == 0))

    def dcg(self, score):
        if len(score) != len(self.labels) or not np.isfinite(score).all():
            raise ValueError('Invalid prediction scores')
        order = np.lexsort((self.tie, -np.asarray(score), self.codes))
        keep = self.positions < 10
        return np.bincount(self.codes[order][keep], weights=(np.exp2(self.labels[order][keep])-1)
                           / np.log2(self.positions[keep]+2), minlength=self.n)

    def per_query(self, score):
        return np.divide(self.dcg(score), self.ideal, out=np.zeros(self.n), where=self.ideal > 0)

    def evaluate(self, score):
        return float(self.per_query(score).mean())

    def feval(self, score, dataset):
        return 'ndcg10_exact', self.evaluate(score), True


def query_split(frame, queries, seed):
    """70/15/15 by canonical query text; identical texts cannot cross folds."""
    text = {q: ' '.join(queries[q].lower().replace('ё', 'е').split()) for q in frame.QueryId.unique()}
    keys = sorted(set(text.values()))
    if len(keys) < 10:
        raise ValueError('Need at least 10 distinct query texts for train/dev/audit')
    keys = np.random.RandomState(seed).permutation(keys)
    n = max(1, int(math.ceil(len(keys)*.15)))
    mapping = {t: ('dev' if i < n else 'audit' if i < 2*n else 'train') for i, t in enumerate(keys)}
    return frame.QueryId.map(lambda q: mapping[text[q]])


def feature_columns(frame, variant):
    cols = [c for c in frame if c not in IDS]
    if variant == 'lexical':
        return [c for c in cols if not c.startswith(('passage_', 'neural_'))]
    if variant == 'passage':
        return [c for c in cols if not c.startswith('neural_')]
    if variant == 'neural':
        return cols
    raise ValueError(variant)


def load_features(args, train=True, with_neural=False):
    root = check_cache(args)
    frame = pd.read_pickle(root/('train.pkl' if train else 'test.pkl'))
    if with_neural:
        p = root/('train_neural.pkl' if train else 'test_neural.pkl')
        if not p.exists():
            raise ValueError(f'Missing {p.name}; run --neural --neural_part all (without --limit) first.')
        other = pd.read_pickle(p)
        if not frame[['QueryId','DocumentId']].equals(other[['QueryId','DocumentId']]):
            raise ValueError('Neural feature row alignment mismatch')
        for c in other:
            if c.startswith('neural_'):
                frame[c] = other[c].to_numpy()
    return frame


def train(args):
    import lightgbm as lgb
    start = time.perf_counter()
    root = args.model_dir
    if (root/'selection.json').exists():
        raise ValueError('This model directory already has an evaluated selection. Use a new --model_dir for a deliberate new experiment.')
    root.mkdir(parents=True, exist_ok=True)
    frame = load_features(args, with_neural=args.with_neural)
    queries = read_json(args.cache_dir/'queries.json')
    split = query_split(frame, queries, args.seed)
    dump(root/'split.json', dict(zip(frame.QueryId, split)))
    parts = {p: frame[split.eq(p)].sort_values(['QueryId', 'ObjectId'], kind='stable').reset_index(drop=True)
             for p in ('train','dev','audit')}
    met = {p: Metric(parts[p]) for p in ('dev','audit')}
    print('Split queries:', {p: d.QueryId.nunique() for p,d in parts.items()})
    results, predictions, candidates = [], {}, {}
    basecols = [c for c in frame if c.startswith('bm25f_') and not c.endswith('_norm')]
    bestbase = max(basecols, key=lambda c: met['dev'].evaluate(parts['dev'][c].to_numpy()))
    for name, col in [('BM25F_tuned', bestbase), ('HW2_formula', 'hw2_score')]:
        candidates[name] = {'kind':'column', 'column':col}
        predictions[name] = {p: parts[p][col].to_numpy() for p in met}
    variants = ['lexical', 'passage'] + (['neural'] if args.with_neural else [])
    for variant in variants:
        cols = feature_columns(frame, variant)
        for leaves in (15, 31):
            name = f'LambdaRank_{variant}_leaves{leaves}'
            params = {'objective':'lambdarank', 'metric':'None', 'label_gain':[0,1,3,7],
                      'lambdarank_truncation_level':13, 'learning_rate':.03, 'num_leaves':leaves,
                      'min_data_in_leaf':50, 'lambda_l2':5., 'feature_fraction':.9,
                      'seed':args.seed, 'num_threads':args.threads, 'deterministic':True,
                      'force_col_wise':True, 'verbosity':-1}
            datasets = {p: lgb.Dataset(parts[p][cols], label=parts[p].Label,
                group=parts[p].groupby('QueryId', sort=False).size().to_numpy(), free_raw_data=False)
                for p in ('train','dev')}
            model = lgb.train(params, datasets['train'], num_boost_round=args.rounds,
                              valid_sets=[datasets['dev']], feval=met['dev'].feval,
                              callbacks=[lgb.early_stopping(args.patience, verbose=False)])
            model.save_model(root/f'{name}.txt')
            predictions[name] = {p: model.predict(parts[p][cols], num_threads=args.threads) for p in met}
            candidates[name] = {'kind':'lightgbm','columns':cols,'params':params,
                                'iterations':model.best_iteration,'model':name+'.txt'}
            print(name, 'dev:', met['dev'].evaluate(predictions[name]['dev']), 'trees:', model.best_iteration, flush=True)
    if args.with_neural:
        for col in ('neural_head', 'neural_passage'):
            candidates[col] = {'kind':'column', 'column':col}
            predictions[col] = {p: parts[p][col].to_numpy() for p in met}
    chosen = max(candidates, key=lambda name: met['dev'].evaluate(predictions[name]['dev']))
    audit_values = {}
    for name in candidates:
        result = {'variant':name, 'selected':name == chosen,
                  'dev_ndcg10':met['dev'].evaluate(predictions[name]['dev']),
                  'audit_ndcg10':met['audit'].evaluate(predictions[name]['audit']),
                  'iterations':candidates[name].get('iterations')}
        results.append(result)
        audit_values[name] = met['audit'].per_query(predictions[name]['audit'])
    pd.DataFrame(results).to_csv(root/'experiments.csv', index=False)
    pd.DataFrame({'QueryId':met['audit'].keys, **audit_values}).to_csv(root/'audit_per_query.csv', index=False)
    imp_path = root/'feature_importance.csv'
    spec = candidates[chosen]
    if spec['kind'] == 'lightgbm':
        model = lgb.Booster(model_file=str(root/spec['model']))
        pd.DataFrame({'feature':spec['columns'], 'gain':model.feature_importance('gain')}).sort_values('gain',ascending=False).to_csv(imp_path,index=False)
        full = frame.sort_values(['QueryId','ObjectId'],kind='stable')
        ds = lgb.Dataset(full[spec['columns']], label=full.Label,
                        group=full.groupby('QueryId',sort=False).size().to_numpy())
        final = lgb.train(spec['params'], ds, num_boost_round=spec['iterations'])
        final.save_model(root/'final_model.txt')
    dump(root/'selection.json', {'variant':chosen, **spec, 'seed':args.seed,
         'cache_manifest':read_json(args.cache_dir/'ready.json')['manifest'],
         'neural_meta': read_json(args.cache_dir/'neural_meta.json') if args.with_neural else None,
         'split_queries':{p:int(d.QueryId.nunique()) for p,d in parts.items()},
         'zero_ideal_queries':{p:m.zero_ideal for p,m in met.items()},
         'elapsed_seconds':time.perf_counter()-start})
    print(pd.DataFrame(results).to_string(index=False))
    print(f'Selected on DEV: {chosen}. Final model refitted on all labels.')


def predict(args):
    import lightgbm as lgb
    spec = read_json(args.model_dir/'selection.json')
    if spec['cache_manifest'] != manifest(args):
        raise ValueError('Model/data provenance mismatch')
    need_neural = any(c.startswith('neural_') for c in spec.get('columns', [spec.get('column','')]))
    if need_neural and read_json(args.cache_dir/'neural_meta.json') != spec['neural_meta']:
        raise ValueError('Neural model/settings differ from training')
    frame = load_features(args, train=False, with_neural=need_neural)
    if spec['kind'] == 'column':
        scores = frame[spec['column']].to_numpy()
    else:
        model = lgb.Booster(model_file=str(args.model_dir/'final_model.txt'))
        scores = model.predict(frame[spec['columns']], num_threads=args.threads)
    if not np.isfinite(scores).all():
        raise ValueError('Non-finite scores')
    args.submission_file.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({'ObjectId':frame.ObjectId, 'Score':scores}).to_csv(args.submission_file,index=False,float_format='%.17g')
    print(f'Saved {len(scores):,} rows to {args.submission_file}')


def neural(args):
    from neural import run
    run(args)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('data_dir', type=Path)
    modes = p.add_mutually_exclusive_group()
    for mode in ('inspect','prepare','train','neural','report'):
        modes.add_argument('--'+mode, action='store_true')
    p.add_argument('--cache_dir',type=Path,default=Path('cache'))
    p.add_argument('--model_dir',type=Path,default=Path('models/cpu'))
    p.add_argument('--submission_file',type=Path)
    p.add_argument('--docs',type=Path)
    p.add_argument('--queries',type=Path,nargs='+')
    p.add_argument('--qrels',type=Path,nargs=1)
    p.add_argument('--threads',type=int,default=4)
    p.add_argument('--workers',type=int,default=4,help='Corpus normalization processes; set 1 for low RAM')
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--rounds',type=int,default=2000)
    p.add_argument('--patience',type=int,default=150)
    p.add_argument('--with_neural',action='store_true')
    p.add_argument('--neural_part',choices=['train','test','all'],default='all')
    p.add_argument('--limit',type=int,default=0,help='Benchmark only; never saved as complete features')
    p.add_argument('--batch_size',type=int,default=4)
    p.add_argument('--max_length',type=int,default=512)
    p.add_argument('--device',default='cuda')
    p.add_argument('--hf_model',default='BAAI/bge-reranker-v2-m3')
    p.add_argument('--revision',default='953dc6f')
    a = p.parse_args()
    if a.workers < 1 or a.threads < 1:
        p.error('workers and threads must be >= 1')
    if a.inspect:
        for f in sorted(a.data_dir.iterdir()):
            if f.is_file():
                print(f.name, f.stat().st_size, 'bytes')
                if f.suffix in ('.csv','.tsv'):
                    with f.open(encoding='utf-8-sig') as source:
                        print('  first row:',source.readline()[:300].rstrip())
        return
    for mode in ('prepare','train','neural'):
        if getattr(a,mode):
            globals()[mode](a)
            return
    if a.report:
        from make_report import create_report
        create_report(a.model_dir)
    elif a.submission_file:
        predict(a)
    else:
        p.error('Choose --inspect, --prepare, --neural, --train, --report or --submission_file')


if __name__ == '__main__':
    main()
