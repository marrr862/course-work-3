"""Builds the condensed (about 30 pages) coursework 'Կուրսային աշխատանք 3 (կրճատ).docx' from the phase-7 docx.

The new body comes from deliverables/Կրճատ_տարբերակ_30էջ_HY.md:
    # / ##            heading 1 / heading 2
    @keep N [a=b]     copy element N of the phase-7 body verbatim (optionally replacing text a with b, e.g. a formula number)
    @fig L IMG CAP SUB   copy a figure (image, caption, note) and number it; {fig:L} in text gives its number
    @ktable L N title    copy table N with a new caption; {tab:L} gives its number
    @table L title + markdown table   build a table in the document's table style
    - text            bullet; '* text' footnote; other lines are body paragraphs
Cited references are renumbered in order of first citation; uncited ones are dropped.
Formatting is cloned from paragraphs and tables already in the document. Update the table of contents in Word.

    <python with python-docx> tools/build_short30_docx.py
"""
import copy
import re
import docx
from docx.oxml.ns import qn
from docx.text.paragraph import Paragraph

ROOT = '/Users/macbook/Desktop/FakeNewsNet-master/practical/'
SRC = ROOT + 'deliverables/Կուրսային աշխատանք 3 (փուլ 7).docx'
DST = ROOT + 'deliverables/Կուրսային աշխատանք 3 (կրճատ).docx'
MD = ROOT + 'deliverables/Կրճատ_տարբերակ_30էջ_HY.md'
d = docx.Document(SRC)
E = list(d.element.body.iterchildren())
T = lambda i: Paragraph(E[i], d).text

H1, H2, BODY, BULLET, TCAP, TTITLE, AFTER_TBL, TBL, FOOT = 65, 66, 67, 374, 108, 109, 111, 356, 358
BODY_FIRST, BIB_HEAD, BIB_FIRST, BIB_LAST = 51, 391, 392, 439
assert T(51) == 'ՆԵՐԱԾՈՒԹՅՈՒՆ' and T(371) == 'ԵԶՐԱԿԱՑՈՒԹՅՈՒՆ' and T(BIB_HEAD).startswith('ՕԳՏԱԳՈՐԾՎԱԾ')
assert T(BIB_FIRST).startswith('Lazer') and T(BIB_LAST).startswith('Metric AI') and T(TCAP) == 'Աղյուսակ 1'
assert T(TBL - 2) == 'Աղյուսակ 18' and T(FOOT).startswith('* validation')
W = '{http://www.w3.org/XML/1998/namespace}space'
MATH = '{http://schemas.openxmlformats.org/officeDocument/2006/math}oMath'


def set_text(p_el, text, bold_lead=None):
    runs = p_el.findall(qn('w:r'))
    keep = next((r for r in runs if r.find(qn('w:t')) is not None), runs[0])
    for r in runs:
        if r is not keep:
            p_el.remove(r)
    for h in p_el.findall(qn('w:hyperlink')):
        p_el.remove(h)
    for t in keep.findall(qn('w:t'))[1:]:
        keep.remove(t)
    rpr = keep.find(qn('w:rPr'))
    if rpr is not None:
        for tag in ('w:b', 'w:bCs', 'w:i', 'w:iCs'):
            if rpr.find(qn(tag)) is not None:
                rpr.remove(rpr.find(qn(tag)))
    t = keep.find(qn('w:t'))
    if t is None:
        t = keep.makeelement(qn('w:t'), {})
        keep.append(t)
    t.text = text
    t.set(W, 'preserve')
    if bold_lead:
        lead = copy.deepcopy(keep)
        lr = lead.find(qn('w:rPr'))
        if lr is None:
            lr = lead.makeelement(qn('w:rPr'), {})
            lead.insert(0, lr)
        lr.insert(0, lr.makeelement(qn('w:b'), {}))
        lead.find(qn('w:t')).text = bold_lead + ' '
        keep.addprevious(lead)
    return p_el


def strip_bookmarks(el):
    for b in list(el.iter(qn('w:bookmarkStart'))) + list(el.iter(qn('w:bookmarkEnd'))):
        b.getparent().remove(b)
    return el


def clone(i, text=None, bold_lead=None):
    el = strip_bookmarks(copy.deepcopy(E[i]))
    return set_text(el, text, bold_lead) if text is not None else el


def replace_in_runs(el, old, new):
    """Replace text inside one w:t so run formatting (bold captions, math labels) is kept."""
    for t in el.iter(qn('w:t')):
        if t.text and old in t.text:
            t.text = t.text.replace(old, new, 1)
            return el
    raise AssertionError(f'{old!r} not found')


def table(rows, first=None):
    tbl = copy.deepcopy(E[TBL])
    trs = tbl.findall(qn('w:tr'))
    head_t, body_t, last_t = trs[0], trs[1], trs[-1]
    for tr in trs:
        tbl.remove(tr)
    n, total = len(rows[0]), 9638
    first = first or (3400 if n > 4 else 4200 if n == 4 else 5200)
    widths = [first] + [(total - first) // (n - 1)] * (n - 1)
    grid = tbl.find(qn('w:tblGrid'))
    for g in list(grid):
        grid.remove(g)
    for w in widths:
        grid.append(grid.makeelement(qn('w:gridCol'), {qn('w:w'): str(w)}))

    def row(tmpl, cells):
        tr = copy.deepcopy(tmpl)
        tcs = tr.findall(qn('w:tc'))
        first_tc, other_tc = tcs[0], tcs[1]
        for tc in tcs:
            tr.remove(tc)
        for k, txt in enumerate(cells):
            tc = copy.deepcopy(first_tc if k == 0 else other_tc)
            tcw = tc.find(qn('w:tcPr')).find(qn('w:tcW'))
            if tcw is not None:
                tcw.set(qn('w:w'), str(widths[k]))
                tcw.set(qn('w:type'), 'dxa')
            set_text(tc.find(qn('w:p')), txt)
            tr.append(tc)
        return tr
    tbl.append(row(head_t, rows[0]))
    for k, r in enumerate(rows[1:]):
        tbl.append(row(last_t if k == len(rows) - 2 else body_t, r))
    return tbl


def table_block(num, title, tbl):
    return [replace_in_runs(clone(TCAP), '1', str(num)), clone(TTITLE, title), tbl, clone(AFTER_TBL)]


# ---------- parse the markdown into elements ----------
lines = open(MD, encoding='utf-8').read().splitlines()
labels, counters = {}, {'tab': 0, 'fig': 0}
for ln in lines:  # number tables and figures first, so text can refer forward
    m = re.match(r'@(table|ktable|fig) (\w+)', ln)
    if m:
        kind = 'fig' if m.group(1) == 'fig' else 'tab'
        counters[kind] += 1
        labels[f'{kind}:{m.group(2)}'] = counters[kind]
ref = lambda s: re.sub(r'\{(tab|fig):(\w+)\}', lambda m: str(labels[f'{m.group(1)}:{m.group(2)}']), s)

existing_h1 = {T(i): i for i in (51, 371)}
new = []
i = 0
while i < len(lines):
    ln = lines[i].rstrip()
    i += 1
    if not ln:
        continue
    if ln.startswith('## '):
        new.append(clone(H2, ln[3:]))
    elif ln.startswith('# '):
        title = ln[2:]
        new.append(strip_bookmarks(copy.deepcopy(E[existing_h1[title]])) if title in existing_h1 else clone(H1, title))
    elif ln.startswith('@keep '):
        parts = ln.split()
        el = strip_bookmarks(copy.deepcopy(E[int(parts[1])]))
        for repl in parts[2:]:
            old, nw = repl.split('=')
            replace_in_runs(el, old, nw)
        new.append(el)
    elif ln.startswith('@fig '):
        _, lab, img, cap, sub = ln.split()
        cap_el = strip_bookmarks(copy.deepcopy(E[int(cap)]))
        old_no = re.match(r'Նկար (\d+)\.', T(int(cap))).group(0)
        replace_in_runs(cap_el, old_no, f'Նկար {labels["fig:" + lab]}.')
        new += [strip_bookmarks(copy.deepcopy(E[int(img)])), cap_el, strip_bookmarks(copy.deepcopy(E[int(sub)]))]
    elif ln.startswith('@ktable '):
        _, lab, n, title = ln.split(' ', 3)
        new += table_block(labels['tab:' + lab], title, strip_bookmarks(copy.deepcopy(E[int(n)])))
    elif ln.startswith('@table '):
        _, lab, title = ln.split(' ', 2)
        rows = []
        while i < len(lines) and lines[i].startswith('|'):
            if not re.match(r'^\|[\s:|-]+\|$', lines[i]):
                rows.append([c.strip() for c in lines[i].strip().strip('|').split('|')])
            i += 1
        new += table_block(labels['tab:' + lab], title, table(rows))
    elif ln.startswith('- '):
        new.append(clone(BULLET, ref(ln[2:])))
    elif ln.startswith('* '):
        new.append(clone(FOOT, ln))
    else:
        txt = ref(ln)
        lead = re.match(r'^(Սահմանափակումներ․|Սահմանափակում․)\s*(.*)$', txt)
        new.append(clone(BODY, lead.group(2), lead.group(1)) if lead else clone(BODY, txt))

# ---------- swap the body ----------
for el in new:
    E[BIB_HEAD].addprevious(el)
for k in range(BODY_FIRST, BIB_HEAD):
    d.element.body.remove(E[k])

# ---------- renumber citations, rebuild the bibliography ----------
CITE = re.compile(r'\[(\d+(?:\s*[,–-]\s*\d+)*)\]')


def nums(group):
    out = []
    for part in re.split(r'\s*,\s*', group):
        m = re.match(r'(\d+)\s*[–-]\s*(\d+)$', part)
        out += list(range(int(m.group(1)), int(m.group(2)) + 1)) if m else [int(part)]
    return out


def text_paragraphs():
    return [el for el in new if el.tag == qn('w:p') and el.find('.//' + MATH) is None]


order = []
for el in text_paragraphs():
    for m in CITE.finditer(''.join(t.text or '' for t in el.iter(qn('w:t')))):
        for n in nums(m.group(1)):
            if n not in order:
                order.append(n)
mapping = {old: k + 1 for k, old in enumerate(order)}


def fmt(ns):
    ns = sorted(set(ns))
    out, k = [], 0
    while k < len(ns):
        j = k
        while j + 1 < len(ns) and ns[j + 1] == ns[j] + 1:
            j += 1
        out.append(f'{ns[k]}–{ns[j]}' if j - k >= 2 else ', '.join(map(str, ns[k:j + 1])))
        k = j + 1
    return '[' + ', '.join(out) + ']'


for el in text_paragraphs():
    before = ''.join(t.text or '' for t in el.iter(qn('w:t')))
    count = len(CITE.findall(before))
    done = 0
    for t in el.iter(qn('w:t')):
        if t.text and CITE.search(t.text):
            done += len(CITE.findall(t.text))
            t.text = CITE.sub(lambda m: fmt(mapping[n] for n in nums(m.group(1))), t.text)
    assert done == count, f'citation split across runs: {before[:80]}'

bib = [E[BIB_FIRST + k] for k in range(BIB_LAST - BIB_FIRST + 1)]
for el in bib:
    d.element.body.remove(el)
anchor = E[BIB_HEAD]
for old in order:
    el = bib[old - 1]
    anchor.addnext(el)
    anchor = el

d.save(DST)
print('saved', DST)
print('tables', counters['tab'], '| figures', counters['fig'], '| references', len(order), 'of', len(bib))
print('dropped references:', sorted(set(range(1, len(bib) + 1)) - set(order)))
