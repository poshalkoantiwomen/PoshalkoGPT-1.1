# PoshalkoGPT-1.1


## about

base model trained to predict the next token on 30m tokens of russian wikipedia

2,557,632 parameters, 4 layers, 6 heads, context 256, bpe 4096

## start

```bash

pip install -r requirements.txt #install

python sample.py --prompt "Израиль" --tokens 1488

# generation options:
--temperature (0.5 to 1.0)
--top-k
--checkpoint

```

## limits

2.5m parameters (stupid asf)

## license

apache-2.0, see [LICENSE](LICENSE)

copyright (C) 2025-2026, poshalko_antiwomen
