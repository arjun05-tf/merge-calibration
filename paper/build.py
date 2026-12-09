"""Inline the generated table rows into the paper (\\input inside tabular breaks \\bottomrule)."""
import re
s = open('merge_calibration_src.tex').read()
s = re.sub(r'\\input\{(tables/[a-z]+\.tex)\}', lambda m: open(m.group(1)).read().rstrip('\n'), s)
open('merge_calibration.tex', 'w').write(s)
