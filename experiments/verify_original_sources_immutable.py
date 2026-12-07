#!/usr/bin/env python
from pathlib import Path
import hashlib

ROOT = Path(__file__).resolve().parents[1]
EXPECTED = {
    'length_exper.py':'d01c5681004f4f5e77421c8d97af5dabd2ad5f67ddd6600aedc71da3253df5e0',
    'model_momentum.py':'686729a045067ddc35bdd7881c91ec92394aadfd1e1dd25077d62c475ccbae9d',
    'model_transition.py':'996f1c4cf2ce640609561189b00019c1a38b654391300b4e2a6cdf03038a554e',
    'utils.py':'c11421f66200d995f91f51ab0839355aaac296259d9c4184a7b9169ad7494d1b',
}

def sha(p):
    h=hashlib.sha256(); h.update(p.read_bytes()); return h.hexdigest()

for folder in ['reference_original','legacy']:
    for name, exp in EXPECTED.items():
        p=ROOT/folder/name
        got=sha(p)
        if got != exp:
            raise SystemExit(f'[FAIL] {folder}/{name}: {got} != {exp}')
print('[ok] reference_original/ and legacy/ exactly match uploaded original SHA256')
