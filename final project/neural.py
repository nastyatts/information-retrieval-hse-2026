import sqlite3
import time
import unicodedata

import numpy as np
import pandas as pd
from solution import (best_passage, check_cache, document, dump, read_json)
from text_utils import Normalizer, WORD_RE


def selected_text(query_tokens, doc, stats):
    _, title, body, _, bt = doc
    terms = sorted(set(query_tokens))
    idf = np.array([stats['idf'].get(t, stats['unseen_idf']) for t in terms])
    _, _, start = best_passage(bt, terms, idf)
    raw = unicodedata.normalize('NFD', body).replace('\u0301','').replace('\u0300','')
    raw = unicodedata.normalize('NFC', raw)
    spans = list(WORD_RE.finditer(raw))
    passage = raw[spans[start].start():spans[min(start+119,len(spans)-1)].end()] if start < len(spans) else body[:1500]
    return title[:1500] + '\n' + body[:12000], title[:1500] + '\n' + passage


def run(args):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    root = check_cache(args)
    if args.device.startswith('cuda') and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable in this Python. Check nvidia-smi and the PyTorch CUDA installation, or use --device cpu.')
    if args.batch_size < 1 or args.limit < 0 or args.max_length < 64:
        raise ValueError('batch_size >= 1, limit >= 0, max_length >= 64 required')
    use_cuda = args.device.startswith('cuda')
    tokenizer = AutoTokenizer.from_pretrained(args.hf_model, revision=args.revision, trust_remote_code=False)
    model = AutoModelForSequenceClassification.from_pretrained(args.hf_model, revision=args.revision,
                        trust_remote_code=False, use_safetensors=True).to(args.device).eval()
    if use_cuda:
        model.half()
        torch.cuda.reset_peak_memory_stats()
    commit = getattr(model.config, '_commit_hash', None) or args.revision
    meta = {'model':args.hf_model,'revision':commit,'max_length':args.max_length,
            'precision':'fp16' if use_cuda else 'fp32', 'views':['title+head','title+best_120_words'],
            'version':1, 'cache_manifest':read_json(root/'ready.json')['manifest']}
    meta_path = root/'neural_meta.json'
    if not args.limit:
        if meta_path.exists() and read_json(meta_path) != meta:
            raise ValueError('Neural settings changed; use a different cache directory to avoid mixing predictions.')
        dump(meta_path,meta)
    checkpoint = None if args.limit else sqlite3.connect(root/'neural_scores.sqlite')
    if checkpoint:
        checkpoint.execute('CREATE TABLE IF NOT EXISTS scores (qid TEXT, did TEXT, head REAL, passage REAL, PRIMARY KEY(qid,did))')
    db = sqlite3.connect(root/'docs.sqlite')
    stats, queries = read_json(root/'stats.json'), read_json(root/'queries.json')
    normalizer = Normalizer()
    qtokens = {q:normalizer.tokens(t) for q,t in queries.items()}

    def infer(batch):
        qs = [tokenizer.decode(tokenizer.encode(q,add_special_tokens=False)[:128],skip_special_tokens=True) for q,_ in batch]
        inputs = tokenizer(qs,[d for _,d in batch],padding=True,truncation='only_second',
                           max_length=args.max_length,return_tensors='pt').to(args.device)
        with torch.inference_mode():
            out = model(**inputs).logits
        if out.shape[-1] != 1:
            raise ValueError('Expected one relevance logit per pair; choose a compatible reranker')
        return out.reshape(-1).float().cpu().numpy()

    start = time.perf_counter()
    measured = 0
    parts = ['train','test'] if args.neural_part == 'all' else [args.neural_part]
    timings = []
    for part in parts:
        frame = pd.read_pickle(root/f'{part}.pkl')[['QueryId','DocumentId']]
        if args.limit:
            frame = frame.sample(n=min(args.limit,len(frame)),random_state=42).sort_index()
        pending, outputs = [], {}

        def flush():
            nonlocal measured
            if not pending:
                return
            inputs = []
            for qid,did,head,passage in pending:
                inputs.extend([(queries[qid],head),(queries[qid],passage)])
            values = np.concatenate([infer(inputs[i:i+args.batch_size]) for i in range(0,len(inputs),args.batch_size)]).reshape(-1,2)
            if not np.isfinite(values).all():
                raise ValueError('Non-finite neural logits')
            rows = []
            for (qid,did,_,_), (head,passage) in zip(pending,values):
                outputs[qid,did] = float(head),float(passage)
                rows.append((qid,did,float(head),float(passage)))
            if checkpoint:
                checkpoint.executemany('INSERT OR REPLACE INTO scores VALUES (?,?,?,?)',rows)
                checkpoint.commit()
            measured += len(pending)
            pending.clear()
            elapsed = time.perf_counter()-start
            print(f'Neural {part}: {measured:,} new document pairs, {measured/elapsed:.2f} pairs/s (two views)',flush=True)

        for row in frame.itertuples(index=False):
            key = row.QueryId,row.DocumentId
            stored = checkpoint.execute('SELECT head,passage FROM scores WHERE qid=? AND did=?',key).fetchone() if checkpoint else None
            if stored:
                outputs[key] = stored
                continue
            doc = document(db,row.DocumentId)
            head,passage = selected_text(qtokens[row.QueryId],doc,stats)
            pending.append((*key,head,passage))
            if len(pending) >= max(32,args.batch_size):
                flush()
        flush()
        if len(outputs) != len(frame.drop_duplicates(['QueryId','DocumentId'])):
            raise ValueError('Neural feature cache incomplete')
        scores = np.array([outputs[q,d] for q,d in frame.itertuples(index=False)])
        frame = frame.copy()
        frame['neural_head'], frame['neural_passage'] = scores[:,0], scores[:,1]
        frame['neural_max'] = np.max(scores,axis=1)
        frame['neural_gap'] = np.abs(scores[:,0]-scores[:,1])
        if not args.limit:
            frame.to_pickle(root/f'{part}_neural.pkl')
        timings.append({'part':part,'rows':len(frame)})
    elapsed = time.perf_counter()-start
    measurement = {'benchmark_only':bool(args.limit),'new_document_pairs':measured,
                   'seconds_excluding_model_load':elapsed,'pairs_per_second':measured/max(elapsed,1e-9),
                   'peak_cuda_gib':torch.cuda.max_memory_allocated()/2**30 if use_cuda else None,
                   'parts':timings,'settings':meta}
    dump(root/('neural_benchmark.json' if args.limit else 'neural_timing.json'),measurement)
    print(measurement)
    db.close()
    if checkpoint:
        checkpoint.close()
