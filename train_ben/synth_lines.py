"""Synthetic Bengali roll lines for the CPU smoke test (not training data): DIR/lines/*.png + DIR/labels.jsonl.

  python train_ben/synth_lines.py DIR N [--seed S]
Rows: {img, text, field, epic}. Text like the roll fields ("নাম : <name>", "পিতার নাম : ...", "বাড়ি নম্বর : 12", "বয়স : 45 লিঙ্গ : পুরুষ").
Needs Bengali fonts (sudo apt install fonts-beng fonts-noto-core) and Pillow with raqm (complex script shaping).
"""
import argparse, glob, json, os, random

import numpy as np
from PIL import Image, ImageDraw, ImageFont

NAMES = ['অমিত', 'সুমিতা', 'রহিম', 'কামরুল', 'দেবাশিস', 'প্রিয়াঙ্কা', 'মৌসুমী', 'শ্যামল', 'জয়ন্ত', 'ফাতেমা', 'বিশ্বজিৎ', 'রাজু',
         'অর্পিতা', 'সঞ্জয়', 'নাসরিন', 'গৌতম', 'তাপস', 'সুব্রত', 'মিঠু', 'আব্দুল']
SURN = ['দাস', 'মণ্ডল', 'বিশ্বাস', 'ঘোষ', 'শেখ', 'রায়', 'সরকার', 'চক্রবর্তী', 'মুখার্জী', 'হালদার', 'বেগম', 'প্রামাণিক']
DIG = '০১২৩৪৫৬৭৮৯'


def text_for(rnd):
    nm = f'{rnd.choice(NAMES)} {rnd.choice(SURN)}'
    num = lambda n: ''.join(rnd.choice(DIG) for _ in range(n)) if rnd.random() < 0.5 else str(rnd.randint(1, 10 ** n - 1))
    f = rnd.choice(['name', 'relation', 'house', 'age'])
    t = {'name': f'নাম : {nm}', 'relation': f'{rnd.choice(["পিতার", "স্বামীর", "মাতার"])} নাম : {nm}',
         'house': f'বাড়ি নম্বর : {num(3)}', 'age': f'বয়স : {num(2)} লিঙ্গ : {rnd.choice(["পুরুষ", "মহিলা"])}'}[f]
    return f, t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out'); ap.add_argument('n', type=int); ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    fonts = sorted(f for f in glob.glob('/usr/share/fonts/truetype/**/*.ttf', recursive=True)
                   if any(k in f for k in ('NotoSansBengali-', 'NotoSerifBengali-', 'Mukti', 'Likhan', 'Ani.ttf')))
    assert fonts, 'no Bengali font: sudo apt install fonts-beng fonts-noto-core'
    rnd = random.Random(a.seed)
    os.makedirs(f'{a.out}/lines', exist_ok=True)
    with open(f'{a.out}/labels.jsonl', 'w', encoding='utf-8') as lf:
        for i in range(a.n):
            field, text = text_for(rnd)
            font = ImageFont.truetype(rnd.choice(fonts), rnd.randint(18, 30), layout_engine=ImageFont.Layout.RAQM)
            x0, y0, x1, y1 = font.getbbox(text)
            im = Image.new('L', (x1 - x0 + 8, y1 - y0 + 8), 255)
            ImageDraw.Draw(im).text((4 - x0, 4 - y0), text, font=font, fill=rnd.randint(0, 60))
            arr = np.asarray(im)
            Image.fromarray(arr).save(f'{a.out}/lines/{i:06d}.png')
            lf.write(json.dumps(dict(img=f'{i:06d}.png', text=text, field=field, epic=f'SYN{i:07d}'), ensure_ascii=False) + '\n')
    print(a.n, 'lines ->', a.out)


if __name__ == '__main__':
    main()
