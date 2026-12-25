# VESPR

View selection and prefix planning for retrieval-augmented generation.

## Build and test

Linux, Python 3.10+, GCC with C++17.

```sh
python -m pip install numpy==2.2.6
g++ -std=c++17 -O3 -fPIC -shared planner.cpp -o planner.so
python -m unittest -v
```

## Usage

`views.py` partitions source units from embeddings and token counts. `select` uses query–View and query–parent cosine scores. Pack dependent Views in source order.

For each library, supply two renderings as `(atom_tokens, history)`. Map atom IDs to token sequences. Each history row contains `(ordered_ids, source_legend_tokens, query_tokens)`.

```python
from vespr import train

mode, planner = train(header, views, parents)
with planner:
    for request in requests:
        order, length, hit = planner.serve(*request[mode])
        print(order, length - hit)
```

`train` chooses `views` or `parents` by historical replay. The default cache holds 5% of the distinct 16-token blocks in the historical View tree. `capacity` sets an explicit block count. `policy` accepts `lru`, `lru2` or `support`.
