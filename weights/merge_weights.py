"""
Reassemble the checkpoint .pth files from their committed chunks.

GitHub rejects files larger than 100 MB, so every checkpoint in this folder is
stored as a set of chunks named <name>.pth.part00, <name>.pth.part01, and so on
(created with `split -b 95m -d -a 2 <name>.pth <name>.pth.part`).

Run this once from the repository root:

    python weights/merge_weights.py

For each group of parts it writes the reassembled <name>.pth next to the chunks.
Existing .pth files are overwritten. The chunks are kept, delete them yourself if
you want to save space.
"""

import glob

parts = glob.glob('weights/**/*.pth.part*', recursive=True)

groups = {}
for part in parts:
    base = part.rsplit('.part', 1)[0]
    groups.setdefault(base, []).append(part)

if not groups:
    print('No .pth.part* chunks found under weights/. Run this from the repository root.')

for base, chunks in sorted(groups.items()):
    chunks.sort()
    with open(base, 'wb') as out:
        for chunk in chunks:
            with open(chunk, 'rb') as f:
                out.write(f.read())
    print('wrote {} from {} parts'.format(base, len(chunks)))
