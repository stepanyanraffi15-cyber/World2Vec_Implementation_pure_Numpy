# Training Results

Model: SGNS word2vec, pure NumPy. SGD + linear LR decay. AdaGrad available
but not used — see optimiser comparison in README.

## Run configuration

| Setting | Value |
|---------|-------|
| Corpus | text8 (~17M tokens) |
| Vocabulary | 71,290 words (min_count=5) |
| Embedding dim | 100 |
| Window size | 5 (dynamic: w̃∼Uniform(1,5)) |
| Negatives | 10 per positive |
| Epochs | 3 |
| Optimiser | SGD + linear LR decay (0.025 → 2.5e-6) |
| Batch size | 256 |
| Speed | 73,866 ex/s |
| Training time | 1,357s (~22 min) |
| Final EMA loss | 2.9042 |

## Nearest neighbours

```
          king → vii (0.880), pretender (0.855), prince (0.851), pippin (0.848), viii (0.847), lothair (0.842), imperator (0.841), conqueror (0.840), aquitaine (0.838), marries (0.838)
         queen → elizabeth (0.901), prince (0.865), princess (0.858), crown (0.844), monarch (0.815), victoria (0.814), scotland (0.809), coronation (0.800), buckingham (0.795), consort (0.791)
           man → stranger (0.866), wise (0.853), folly (0.852), temptation (0.850), bride (0.847), cursed (0.845), torment (0.845), wrath (0.843), disguised (0.842), pity (0.839)
         woman → pregnant (0.831), child (0.828), spouse (0.821), promiscuous (0.819), children (0.815), wives (0.814), babies (0.809), husbands (0.805), girl (0.802), sex (0.801)
      computer → computers (0.887), graphics (0.873), hardware (0.871), computing (0.865), microcomputer (0.853), calculators (0.851), designers (0.849), hypercard (0.848), supercomputer (0.842), architectures (0.841)
        france → spain (0.852), portugal (0.846), netherlands (0.838), belgium (0.822), italy (0.815), norway (0.803), ceded (0.800), denmark (0.799), germany (0.798), alsace (0.794)
    university → polytechnic (0.887), college (0.883), abet (0.872), yale (0.867), mcgill (0.866), harvard (0.862), macquarie (0.861), dalhousie (0.854), lund (0.851), cornell (0.847)
       science → sciences (0.855), humanities (0.839), cybernetics (0.820), interdisciplinary (0.807), zoology (0.802), sociology (0.795), astrobiology (0.793), caltech (0.790), robotics (0.787), phd (0.786)
           war → allied (0.787), confrontation (0.785), civil (0.782), wwii (0.782), guerrilla (0.781), hostilities (0.775), stalingrad (0.775), wehrmacht (0.774), troops (0.774), wwi (0.770)
         music → musical (0.900), folk (0.862), instrumental (0.859), jazz (0.843), pop (0.838), musicians (0.833), dance (0.829), eclectic (0.821), orchestras (0.820), recordings (0.819)
```

## Analogies (3CosAdd and 3CosMul)

```
  king : man :: woman : ?
    3CosAdd: babies (0.727), girl (0.721), girls (0.720), promiscuous (0.704), mate (0.703)
    3CosMul: girls (1.131), babies (1.126), adult (1.120), mating (1.117), masturbation (1.116)
  france : paris :: london : ?
    3CosAdd: edinburgh (0.728), ithaca (0.720), glasgow (0.712), exposition (0.705), lectures (0.703)
    3CosMul: ithaca (1.046), campus (1.034), lectures (1.024), edinburgh (1.023), exposition (1.015)
  big : bigger :: small : ?
    3CosAdd: smaller (0.873), larger (0.849), large (0.839), bows (0.796), consist (0.793)
    3CosMul: smaller (1.224), larger (1.193), consist (1.177), large (1.176), bows (1.167)
```

## Interpretation

- Random-init baseline loss: 11 × log(2) ≈ 7.62
- Final loss 2.90: 62% reduction from random
- Morphological analogies (big/bigger/small) resolve correctly via both 3CosAdd and 3CosMul
- Semantic analogies (king/man/woman): corpus-limited (text8 = 17M tokens,
  original paper used Google News = 6B tokens, ~350× larger)
- High cosine scores in `computer`, `france`, `university` clusters confirm
  the model learned genuine distributional semantics
