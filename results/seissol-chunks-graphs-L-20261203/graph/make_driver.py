"""Reuse the chunk CLI job, source checks and statistics for the selected variants."""
from pathlib import Path
g = Path(__file__).resolve().parent
c = g.parent/'chunks'
keys = (g/'variants.txt').read_text().split()
script = (c/'run.sh').read_text()
names = 'c1536 c2048 c2560 c3072'.split()
script = script.replace(' '.join(names),' '.join(keys)).replace(' '.join(reversed(names)),' '.join(reversed(keys)))
script = script.replace('        python -m hpcagent_bench.cli','        export SEISSOL_MODE=${name#*_} SEISSOL_SETUP="$out/$name-r$round-setup.jsonl"\n        python -m hpcagent_bench.cli')
(g/'run.sh').write_text(script)
summary = (c/'summarize.py').read_text()
a, b = summary.index("labels = "), summary.index("with sqlite3")
labels = {key:key[1:].replace('_',' cells, ') for key in keys}
summary = summary[:summary.index('best = min(')] + summary[summary.index('style.apply()'):]
(g/'summarize.py').write_text((summary[:a]+'labels = '+repr(labels)+'\n'+summary[b:]).replace('len(checks) == 30','len(checks) == 34'))
