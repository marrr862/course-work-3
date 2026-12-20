"""Builds 'Կուրսային աշխատանք 3 (փուլ 6).docx' from the stage-5 version.

Adds sections 5.7-5.11 (stage-5 audit, LLM comparison, McNemar tests, seed variance, extra experiments) from
deliverables/Նոր_բաժիններ_HY.md, their tables and figures, the conclusion items and references [30]-[36].
Formatting is cloned from paragraphs, tables and figures already in the document.

    PYTHONPATH=<dir with python-docx> .venv/bin/python tools/build_stage6_docx.py
"""
import copy
import re
import docx
from docx.oxml.ns import qn
from docx.text.paragraph import Paragraph
from PIL import Image

ROOT = '/Users/macbook/Desktop/FakeNewsNet-master/practical/'
SRC = ROOT + 'deliverables/Կուրսային աշխատանք 3 (փուլ 5).docx'
DST = ROOT + 'deliverables/Կուրսային աշխատանք 3 (փուլ 6).docx'
MD = ROOT + 'deliverables/Նոր_բաժիններ_HY.md'
d = docx.Document(SRC)
E = list(d.element.body.iterchildren())
T = lambda i: Paragraph(E[i], d).text

HEAD2, BODY, BULLET, FIG, FIGCAP, FIGSUB, TCAP, TTITLE, TBL, AFTER_TBL, BIB = 223, 224, 252, 225, 226, 227, 228, 229, 230, 231, 287
assert T(223).startswith('5.6.') and T(246) == 'ԵԶՐԱԿԱՑՈՒԹՅՈՒՆ' and T(226).startswith('Նկար 8') and T(228) == 'Աղյուսակ 6'
assert T(251).startswith('FakeNewsNet-ի թվիթների') and T(287).startswith('Ke G.') and '112 ավտոմատ' in T(167)

W = '{http://www.w3.org/XML/1998/namespace}space'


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
    t = keep.find(qn('w:t')); t.text = text; t.set(W, 'preserve')
    if bold_lead:
        lead = copy.deepcopy(keep)
        lr = lead.find(qn('w:rPr'))
        if lr is None:
            lr = lead.makeelement(qn('w:rPr'), {}); lead.insert(0, lr)
        lr.insert(0, lr.makeelement(qn('w:b'), {}))
        lead.find(qn('w:t')).text = bold_lead + ' '
        keep.addprevious(lead)
    return p_el


def clone(i, text=None, bold_lead=None):
    el = copy.deepcopy(E[i])
    return set_text(el, text, bold_lead) if text is not None else el


img_id = [9100]


def image(path):
    el = copy.deepcopy(E[FIG])
    rid, _ = d.part.get_or_add_image(path)
    el.find('.//' + qn('a:blip')).set(qn('r:embed'), rid)
    w, h = Image.open(path).size
    ext = el.find('.//' + qn('wp:extent'))
    cx = int(ext.get('cx')); cy = int(cx * h / w)
    ext.set('cy', str(cy))
    for e in el.iter(qn('a:ext')):
        if e.get('cx'):
            e.set('cx', str(cx)); e.set('cy', str(cy))
    img_id[0] += 1
    el.find('.//' + qn('wp:docPr')).set('id', str(img_id[0]))
    return el


def table(rows):
    """Table with len(rows[0]) columns in the style of table 6: the first column wide, the rest equal."""
    tbl = copy.deepcopy(E[TBL])
    trs = tbl.findall(qn('w:tr'))
    head_t, body_t, last_t = trs[0], trs[1], trs[-1]
    for tr in trs:
        tbl.remove(tr)
    n = len(rows[0]); total = 9638
    first = 3400 if n > 2 else 4800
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
                tcw.set(qn('w:w'), str(widths[k])); tcw.set(qn('w:type'), 'dxa')
            set_text(tc.find(qn('w:p')), txt)
            tr.append(tc)
        return tr
    tbl.append(row(head_t, rows[0]))
    for k, r in enumerate(rows[1:]):
        tbl.append(row(last_t if k == len(rows) - 2 else body_t, r))
    return tbl


# ---------- text from the markdown file ----------

CITES = [('ՄակՆեմարի ճշգրիտ թեստով,', 'ՄակՆեմարի ճշգրիտ թեստով [30, 31],'),
         ('Հոլմի ուղղումը։', 'Հոլմի ուղղումը [32]։'),
         ('`qwen3:8b` լեզվային մոդելը', '`qwen3:8b` լեզվային մոդելը [34]'),
         ('պատահական սկզբնարժեքից (seed)։', 'պատահական սկզբնարժեքից (seed) [35]։'),
         ('գծային SHAP արժեքները', 'գծային SHAP արժեքները [33]'),
         ('95% bootstrap միջակայք)', '95% bootstrap միջակայք [36])'),
         ('(`reports/significance/fig_mcnemar.png`)', '(նկ. 9)')]
FIGS = {'5.9': [('Տեքստային հատկանիշների ամբողջ աճն', 'reports/significance/fig_mcnemar.png',
                 'Նկար 9. Մոդելների զույգային համեմատությունը ՄակՆեմարի թեստով',
                 'Բջիջներում՝ p-արժեքներն առանց ուղղման, գույնը՝ −log10(p)։ Մուգ բջիջները նշանակալի տարբերություններն են։')],
        '5.11': [('Տվյալների կրկնապատկումը', 'reports/extra/fig_learning_curve.png', 'Նկար 10. FakeNewsNet-ի ուսուցման կորը',
                  'Թեստային macro-F1-ը՝ կախված ուսուցման վերնագրերի քանակից (լոգարիթմական սանդղակ), 3 ենթաընտրանքի միջինը և ստանդարտ շեղումը։'),
                 ('Բառային աղավաղումները', 'reports/extra/fig_robustness.png', 'Նկար 11. Կայունությունը վերնագրի աղավաղումների նկատմամբ',
                  'Թեստային macro-F1, %։ Ներքևի տողը՝ «տեքստ + հղում» մոդելը առանց հղման։'),
                 ('Բաղադրիչների ներդրում', 'reports/extra/fig_importance.png', 'Նկար 12. Փուլ 4-ի մետա-մոդելների բաղադրիչների ներդրումը',
                  'Գծային SHAP արժեքների միջին բացարձակ մեծության մասնաբաժինը, %։')]}
TITLES = {'5.7': ['Պատահական և ժամանակային բաժանումների համեմատությունը (FakeNewsNet, macro-F1)'],
          '5.8': ['Համեմատություն մեծ լեզվային մոդելի հետ (macro-F1)'],
          '5.9': ['ՄակՆեմարի թեստի արդյունքները (FakeNewsNet, թեստ)'],
          '5.10': ['Փուլ 4-ի արդյունքները տարբեր seed-երով (FakeNewsNet, macro-F1)'],
          '5.11': ['Ուսուցման կորը (FakeNewsNet, թեստային macro-F1)', 'Կայունությունը վերնագրի աղավաղումների նկատմամբ (macro-F1)',
                   'Այլ տիրույթ տեղափոխում (macro-F1)'],
          '5.12': ['Աշխատանքի հիմնական արդյունքների ամփոփում (թեստային macro-F1)'],
          '5.13': []}


def fix(s):
    s = s.replace('`', '').replace('**', '').replace('\\*', '*')
    s = re.sub(r'(բաժիններ\s+)((?:\d\.\d+(?:,\s*)?)+)', lambda m: m.group(1) + m.group(2).replace('.', '§'), s)
    s = re.sub(r'(\d)\.(\d)', r'\1,\2', s)                                    # decimal comma, as in the document
    s = re.sub(r'\b([1-5]),(\d{1,2})(\s+(?:բաժ|բաժն))', r'\1.\2\3', s)          # section numbers stay with a dot
    s = re.sub(r'(բաժին|բաժնի|բաժնում)\s+([1-5]),(\d{1,2})', r'\1 \2.\3', s)
    return s.replace('§', '.')


def parse():
    text = open(MD, encoding='utf-8').read()
    for a, b in CITES:
        assert a in text, a
        text = text.replace(a, b, 1)
    sections, cur = {}, None
    lines = text.splitlines(); i = 0
    while i < len(lines):
        ln = lines[i].rstrip()
        if ln.startswith('## '):
            title = ln[3:].strip(); key = title.split()[0].rstrip('.')
            cur = sections.setdefault(key, {'title': title, 'items': []})
        elif cur is None or not ln:
            pass
        elif ln.startswith('|'):
            block = []
            while i < len(lines) and lines[i].startswith('|'):
                if not re.match(r'^\|[\s:|-]+\|$', lines[i]):
                    block.append([fix(c.strip()) for c in lines[i].strip().strip('|').split('|')])
                i += 1
            cur['items'].append(('table', block)); continue
        else:
            m = re.match(r'^\*\*(.+?)\*\*\s*(.*)$', ln)
            b = re.match(r'^- (?:\*\*(.+?)\*\*\s*)?(.*)$', ln)
            if b:
                cur['items'].append(('bullet', fix(b.group(2)), fix(b.group(1)) if b.group(1) else None))
            elif m:
                cur['items'].append(('lead', fix(m.group(1)), fix(m.group(2))))
            elif re.match(r'^\d+\. ', ln):
                cur['items'].append(('item', fix(re.sub(r'^\d+\. ', '', ln))))
            else:
                cur['items'].append(('para', fix(ln.strip('*') if ln.startswith('*(') else ln)))
        i += 1
    return sections


S = parse()
els, tno, fno = [], 7, 9
for key in ['5.7', '5.8', '5.9', '5.10', '5.11', '5.12', '5.13']:
    sec = S[key]; titles = list(TITLES[key]); figs = list(FIGS.get(key, []))
    els.append(clone(HEAD2, sec['title'].replace('`', '')))
    items = sec['items']
    for k, it in enumerate(items):
        nxt = items[k + 1] if k + 1 < len(items) else None
        if it[0] == 'table':
            els += [clone(TCAP, f'Աղյուսակ {tno}'), clone(TTITLE, titles.pop(0)), table(it[1]), clone(AFTER_TBL)]
            tno += 1; continue
        if it[0] == 'bullet':
            els.append(clone(BULLET, it[1], it[2])); continue
        txt = it[2] if it[0] == 'lead' else it[1]
        if nxt and nxt[0] == 'table' and txt.endswith(')։'):
            txt = txt[:-2] + f', աղյուսակ {tno})։'
        elif nxt and nxt[0] == 'table' and txt.endswith('։'):
            txt = txt[:-1] + f' (աղյուսակ {tno})։'
        body = clone(BODY, txt, it[1] if it[0] == 'lead' else None)
        els.append(body)
        head = it[1] if it[0] == 'lead' else txt
        if figs and head.startswith(figs[0][0]):
            _, path, cap, sub = figs.pop(0)
            assert f'Նկար {fno}.' in cap
            els += [image(ROOT + path), clone(FIGCAP, cap), clone(FIGSUB, sub)]; fno += 1
    assert not titles and not figs, (key, titles, figs)

anchor = E[245]
for el in els:
    anchor.addnext(el); anchor = el

# ---------- small updates elsewhere ----------
set_text(E[64], T(64) + ' Հինգերորդ գլխում ներկայացված են նաև սոցիալական համատեքստի արդյունքների աուդիտը, մեծ լեզվային մոդելի հետ համեմատությունը, վիճակագրական նշանակալիության և կայունության ստուգումները։')
set_text(E[167], T(167).replace('112 ավտոմատ թեստով', '127 ավտոմատ թեստով'))
set_text(E[245], T(245)[:-1] + ' (բաժին 5.7)։')
assert '112 ավտոմատ' in T(256)
set_text(E[256], T(256).replace('112 ավտոմատ թեստով', '127 ավտոմատ թեստով'))
set_text(E[251], 'FakeNewsNet-ի թվիթների նույնացուցիչներից վերականգնված տարածման հատկանիշներով (փուլ 5, հետազոտական) macro-F1-ը հասել է 92,36%-ի։ Աուդիտը ցույց տվեց, որ երկարատև տարածման հատկանիշները մասամբ արտացոլում են տվյալների հավաքման արտեֆակտը, իսկ առաջին 24 ժամվա ազդանշանը կայուն է ժամանակային բաժանման վրա և նշանակալիորեն բարելավում է տեքստային մոդելը։ Ուստի փուլ 5-ի հիմնական արդյունքը 89,67% macro-F1 է, իսկ 92,36%-ը՝ վերին գնահատական։')
concl = [it[1] for it in S['Եզրակացության']['items'] if it[0] == 'item'][1:]
anchor = E[252]
for t in concl:
    el = clone(BULLET, t); anchor.addnext(el); anchor = el
for i, a, b in [(141, 'RoBERTa-base մոդելը', 'RoBERTa-base մոդելը [37]'), (142, 'ELECTRA-base', 'ELECTRA-base [38]'),
                (150, 'NLLB-200 մոդելով', 'NLLB-200 մոդելով [39]')]:
    assert a in T(i), (i, a)
    set_text(E[i], T(i).replace(a, b, 1))
set_text(E[257], T(257) + ' Այլ թեմատիկ տիրույթներ տեղափոխման ցածր արդյունքը (բաժին 5.11) ցույց է տալիս նաև տիրույթային ադապտացիայի մեթոդների անհրաժեշտությունը։')

refs = ['McNemar Q. Note on the sampling error of the difference between correlated proportions or percentages // Psychometrika. – 1947. – Vol. 12, No. 2. – P. 153–157.',
        'Dietterich T. G. Approximate Statistical Tests for Comparing Supervised Classification Learning Algorithms // Neural Computation. – 1998. – Vol. 10, No. 7. – P. 1895–1923.',
        'Holm S. A Simple Sequentially Rejective Multiple Test Procedure // Scandinavian Journal of Statistics. – 1979. – Vol. 6, No. 2. – P. 65–70.',
        'Lundberg S. M., Lee S.-I. A Unified Approach to Interpreting Model Predictions // Advances in Neural Information Processing Systems 30. – 2017. – P. 4765–4774.',
        'Qwen Team. Qwen3 Technical Report // arXiv:2505.09388. – 2025.',
        'Bouthillier X., Delaunay P., Bronzi M. et al. Accounting for Variance in Machine Learning Benchmarks // Proceedings of Machine Learning and Systems 3 (MLSys). – 2021.',
        'Efron B., Tibshirani R. J. An Introduction to the Bootstrap. – New York: Chapman & Hall, 1993. – 436 p.',
        'Liu Y., Ott M., Goyal N. et al. RoBERTa: A Robustly Optimized BERT Pretraining Approach // arXiv:1907.11692. – 2019.',
        'Clark K., Luong M.-T., Le Q. V., Manning C. D. ELECTRA: Pre-training Text Encoders as Discriminators Rather Than Generators // Proceedings of ICLR 2020.',
        'NLLB Team, Costa-jussà M. R., Cross J. et al. No Language Left Behind: Scaling Human-Centered Machine Translation // arXiv:2207.04672. – 2022.',
        'Pérez-Rosas V., Kleinberg B., Lefevre A., Mihalcea R. Automatic Detection of Fake News // Proceedings of COLING 2018. – P. 3391–3401.',
        'Hu B., Sheng Q., Cao J. et al. Bad Actor, Good Advisor: Exploring the Role of Large Language Models in Fake News Detection // Proceedings of AAAI 2024. – Vol. 38.',
        'Silva A., Luo L., Karunasekera S., Leckie C. Embracing Domain Differences in Fake News: Cross-domain Fake News Detection using Multi-modal Data // Proceedings of AAAI 2021. – Vol. 35.']
anchor = E[BIB]
for r in refs:
    el = clone(BIB, r); anchor.addnext(el); anchor = el

d.save(DST)
print('saved', DST, '| tables 7 ..', tno - 1, '| figures 9 ..', fno - 1)
