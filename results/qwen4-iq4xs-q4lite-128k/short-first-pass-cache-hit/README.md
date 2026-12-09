# First short pass, 07:20 UTC — not the formal cold numbers

This file is the short arm written by the single run that started at 07:20:14 UTC.
An aborted duplicate client, started about one second earlier and killed before it
wrote any bench numbers, had already sent the same fixed-seed 4k and 32k prompts
to the same server. Those two cold mixed rows are prompt-cache hits:

```
CTX~4k prompt=937 total=1.7s rate=  539 tok/s
CTX~32k prompt=7543 total=2.3s rate= 3296 tok/s
```

The formal short-arm numbers are the rerun after the server was restarted, which
cleared the prompt cache: `../bench-strata-q4lite-rtx5050.txt` and
`../short-clean-rerun/`.
