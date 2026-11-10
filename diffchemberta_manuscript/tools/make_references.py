"""Nature-style bibliography generator.

Reads references.bib, collects the keys cited in template.tex (in order of first appearance, as Nature numbers references),
and writes references_nature.tex: a self-contained `thebibliography` environment formatted like

    Surname, A. B., Surname, C. & Surname, D. Title in sentence case. Journal Vol, pages (year).

(more than five authors -> "First, A. B. et al."; preprints -> "Preprint at <url> (year)").
No .bst file is needed, so the manuscript compiles with a plain `pdflatex` run (twice, to resolve the numbers).

Run after adding or removing citations:   python tools/make_references.py
"""
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, '..')
BIB = os.path.join(ROOT, 'references.bib')
TEX = os.path.join(ROOT, 'template.tex')
OUT = os.path.join(ROOT, 'references_nature.tex')


# ----------------------------------------------------------------------------- bib parsing
def parse_bib(text):
    entries = {}
    i = 0
    n = len(text)
    while True:
        m = re.compile(r'@(\w+)\s*\{\s*([^,\s]+)\s*,').search(text, i)
        if not m:
            break
        typ, key = m.group(1).lower(), m.group(2)
        j = m.end()
        fields = {}
        while j < n:
            while j < n and text[j] in ' \t\r\n,':
                j += 1
            if j >= n or text[j] == '}':
                j += 1
                break
            m2 = re.compile(r'(\w+)\s*=\s*').match(text, j)
            if not m2:
                raise ValueError(f'cannot parse field near: {text[j:j + 60]!r}')
            name = m2.group(1).lower()
            j = m2.end()
            if text[j] == '{':
                depth, k = 1, j + 1
                while depth:
                    depth += {'{': 1, '}': -1}.get(text[k], 0)
                    k += 1
                value = text[j + 1:k - 1]
                j = k
            elif text[j] == '"':
                k = text.index('"', j + 1)
                value = text[j + 1:k]
                j = k + 1
            else:
                m3 = re.compile(r'[^,}\s]+').match(text, j)
                value = m3.group(0)
                j = m3.end()
            fields[name] = ' '.join(value.split())
        entries[key] = dict(type=typ, **fields)
        i = j
    return entries


# ----------------------------------------------------------------------------- formatting
def initials(given):
    out = []
    for tok in given.replace('.', '. ').split():
        parts = tok.split('-')
        conv = []
        for p in parts:
            p = p.strip('.')
            conv.append(p[0] + '.' if p else '')
        out.append('-'.join(conv))
    return ' '.join(out)


def fmt_authors(raw):
    names = [a.strip() for a in re.split(r'\s+and\s+', raw)]
    others = names and names[-1].lower() == 'others'
    if others:
        names = names[:-1]
    out = []
    for nm in names:
        if nm.startswith('{') and nm.endswith('}'):
            out.append(nm[1:-1])
        elif ',' in nm:
            last, given = [s.strip() for s in nm.split(',', 1)]
            out.append(f'{last}, {initials(given)}')
        else:
            out.append(nm)
    if others or len(out) > 5:
        return out[0] + ' et al.'
    if len(out) == 1:
        return out[0]
    return ', '.join(out[:-1]) + ' \\& ' + out[-1]


def end_sentence(s):
    s = s.strip()
    return s if s.endswith(('.', '?', '!')) else s + '.'


def fmt_entry(e):
    au = fmt_authors(e.get('author', ''))
    au = au if au.endswith('.') else au + '.'
    title = end_sentence(e['title'])
    year = e.get('year', '')
    yr = f' ({year})' if year else ''
    t = e['type']
    if t == 'article':
        vol = f" \\textbf{{{e['volume']}}}" if e.get('volume') else ''
        pages = f", {e['pages']}" if e.get('pages') else ''
        return f"{au} {title} \\textit{{{e['journal']}}}{vol}{pages}{yr}."
    if t == 'inproceedings':
        pages = f" {e['pages']}" if e.get('pages') else ''
        return f"{au} {title} In \\textit{{{e['booktitle']}}}{pages}{yr}."
    if t == 'misc' and e.get('eprint'):
        return f"{au} {title} Preprint at \\url{{https://arxiv.org/abs/{e['eprint']}}}{yr}."
    if t == 'misc':
        how = f" {e['howpublished']}" if e.get('howpublished') else ''
        return f"{au} {title}{how}{yr}."
    raise ValueError(f"unsupported entry type {t}")


# ----------------------------------------------------------------------------- main
def cited_keys(tex):
    body = tex.split(r'\begin{document}', 1)[-1]
    body = re.sub(r'(?m)^\s*%.*$', '', body)           # drop whole-line comments
    body = re.sub(r'(?<!\\)%.*', '', body)             # and trailing comments
    keys = []
    for m in re.finditer(r'\\cite[a-z]*\*?(?:\[[^\]]*\])*\{([^}]*)\}', body):
        for k in m.group(1).split(','):
            k = k.strip()
            if k and k not in keys:
                keys.append(k)
    return keys


def main():
    bib = parse_bib(open(BIB, encoding='utf-8').read())
    tex = open(TEX, encoding='utf-8').read()
    keys = cited_keys(tex)
    missing = [k for k in keys if k not in bib]
    if missing:
        print('ERROR: cited but not in references.bib:', missing)
        sys.exit(1)
    unused = [k for k in bib if k not in keys]
    lines = ['% Generated by tools/make_references.py - do not edit by hand.',
             f'\\begin{{thebibliography}}{{{max(99, len(keys))}}}', '\\small', '\\setlength{\\itemsep}{1pt}']
    for k in keys:
        lines.append(f'\\bibitem{{{k}}} {fmt_entry(bib[k])}')
    lines.append('\\end{thebibliography}')
    with open(OUT, 'w', encoding='utf-8') as fp:
        fp.write('\n'.join(lines) + '\n')
    print(f'{len(keys)} cited references written to references_nature.tex')
    if unused:
        print('in references.bib but not cited:', ', '.join(unused))


if __name__ == '__main__':
    main()
