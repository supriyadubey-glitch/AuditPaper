"""Create the public manifest from the private unified.csv.
Drops every MIDRC row (the MIDRC data use agreement is per user; MIDRC users rebuild
that part with their own account). Run once, check the output by eye, then commit it.
usage: python tools/make_public_manifest.py path/to/unified.csv manifests/manifest_tbx11k_nlm.csv
"""
import sys, pandas as pd
src, dst = sys.argv[1], sys.argv[2]
m = pd.read_csv(src)
print('columns:', list(m.columns)); print(m['dataset'].value_counts())
public = m[~m['dataset'].astype(str).str.contains('midrc', case=False)].copy()
# path8 has not been checked here: confirm it is not a private path or patient-linked ID before releasing.
print('example path8 values:', public['path8'].head(5).tolist() if 'path8' in public else 'n/a')
public.to_csv(dst, index=False); print('wrote', len(public), 'of', len(m), 'rows ->', dst)
