"""mkadj.py TRUTH OUT: eye decisions as rules. (1) S13 house numbers 'TI <n>' / 'Ti <n>' : the print is 'Ti' (16 of 16 high-res twin
crops checked by eye, 2026-11-30; the 240 dpi engK11 twin read 'TI' in some): truth = 'Ti' + rest."""
import json, re, sys
out = open(sys.argv[2], 'w'); n = 0
for l in open(sys.argv[1]):
    t = json.loads(l)
    z = t['twin'].get('house_no')
    if z and re.match(r'^T[Ii](?=[\s\-]|\d)', z):
        out.write(json.dumps(dict(key=t['key'], field='house_no', truth='Ti' + z[2:], why='print Ti (16/16 hi-res crops)')) + '\n'); n += 1
print('adjudications', n)
