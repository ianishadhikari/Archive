"""Generate BGE-M3 dense embeddings for annex chunks; no database changes."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from FlagEmbedding import BGEM3FlagModel

BASE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verified-only', action='store_true',
                        help='Exclude chunks awaiting human review')
    args = parser.parse_args()
    folder = BASE 
    source = Path(__file__).parent / "all_annexes.json"
    output = folder / ('annexes_verified_with_embeddings.json' if args.verified_only
                       else 'annexes_with_embeddings.json')

    with source.open(encoding='utf-8') as f:
        chunks = json.load(f)
    if not isinstance(chunks, list):
        raise ValueError('Expected a JSON list of chunks')
    ids = [c['chunk_id'] for c in chunks]
    if len(ids) != len(set(ids)):
        raise ValueError('Duplicate chunk IDs')
    selected = [c for c in chunks
                if not args.verified_only or c.get('needs_verification') is False]
    if not selected:
        raise ValueError('No eligible annex chunks')

    texts = []
    for c in selected:
        fields = [c.get('source_document'), c.get('annex_title') or c.get('title'),
                  'अनुसूची-' + str(c.get('annex_number', '')),
                  c.get('related_rule'), c.get('summary'), c.get('content')]
        text = '\n'.join(str(v).strip() for v in fields if v)
        texts.append(text)
    pending = sum(c.get('needs_verification') is not False for c in selected)
    print(f'Loaded {len(selected)} chunks; {pending} awaiting verification.')
    if pending:
        print('WARNING: Draft embeddings only. Do not use unverified legal facts in answers.')

    model = BGEM3FlagModel('BAAI/bge-m3', use_fp16=torch.cuda.is_available())
    result = model.encode(texts, batch_size=4, max_length=2048,
                          return_dense=True, return_sparse=False,
                          return_colbert_vecs=False)
    vectors = np.asarray(result['dense_vecs'])
    if vectors.shape != (len(selected), 1024) or not np.isfinite(vectors).all():
        raise ValueError(f'Invalid embedding array: {vectors.shape}')
    records = [dict(c, embedding=v.tolist()) for c, v in zip(selected, vectors)]
    temp = output.with_suffix('.tmp')
    with temp.open('w', encoding='utf-8') as f:
        json.dump(records, f, ensure_ascii=False, indent=2, allow_nan=False)
    temp.replace(output)
    print(f'Saved {len(records)} embeddings; dimension: 1024')
    print(f'Output: {output}')


if __name__ == '__main__':
    main()
