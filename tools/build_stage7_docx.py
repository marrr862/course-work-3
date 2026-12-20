"""Builds 'Կուրսային աշխատանք 3 (փուլ 7).docx' from the stage-6 version.

Adds sections 5.12-5.15 (PolitiFact 2007-2026, the "not sure" answer, CoAID style audit, Armenian input) from
deliverables/Նոր_բաժիններ_փուլ7_HY.md before the old summary, renumbers the summary and ethics sections to
5.16-5.17, adds a table of the new results, updates the introduction, sections 4.6-4.7, the conclusion and
references [43]-[48]. Formatting is cloned from paragraphs and tables already in the document.

    <python with python-docx> tools/build_stage7_docx.py
The table of contents is a Word field: update it in Word (or LibreOffice) after building.
"""
import copy
import json
import os
import re
import sys
import docx
from docx.oxml.ns import qn
from docx.text.paragraph import Paragraph

ROOT = '/Users/macbook/Desktop/FakeNewsNet-master/practical/'
SRC = ROOT + 'deliverables/Կուրսային աշխատանք 3 (փուլ 6).docx'
DST = ROOT + 'deliverables/Կուրսային աշխատանք 3 (փուլ 7).docx'
MD = ROOT + 'deliverables/Նոր_բաժիններ_փուլ7_HY.md'
d = docx.Document(SRC)
E = list(d.element.body.iterchildren())
T = lambda i: Paragraph(E[i], d).text

HEAD2, BODY, TCAP, TTITLE, TBL, AFTER_TBL, BULLET, BIB = 317, 318, 319, 320, 321, 322, 335, 390
assert T(317) == '5.12. Արդյունքների ամփոփում' and T(325).startswith('5.13.') and T(319) == 'Աղյուսակ 14'
assert T(332) == 'ԵԶՐԱԿԱՑՈՒԹՅՈՒՆ' and T(390).startswith('Silva A.') and '127 ավտոմատ' in T(167) and '127 ավտոմատ' in T(346)
assert T(170).startswith('Համակարգին ավելացվել է Telegram բոտ') and T(347).startswith('Հետագա զարգացման')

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


def clone(i, text=None, bold_lead=None):
    el = copy.deepcopy(E[i])
    for b in list(el.iter(qn('w:bookmarkStart'))) + list(el.iter(qn('w:bookmarkEnd'))):
        b.getparent().remove(b)  # bookmarks must stay unique
    return set_text(el, text, bold_lead) if text is not None else el


def bookmark(p_el, name, bid):
    start = p_el.makeelement(qn('w:bookmarkStart'), {qn('w:id'): str(bid), qn('w:name'): name})
    end = p_el.makeelement(qn('w:bookmarkEnd'), {qn('w:id'): str(bid)})
    runs = p_el.findall(qn('w:r'))
    runs[0].addprevious(start)
    runs[-1].addnext(end)


def table(rows, first=None):
    """Table in the style of the summary table: the first column wide, the rest equal."""
    tbl = copy.deepcopy(E[TBL])
    trs = tbl.findall(qn('w:tr'))
    head_t, body_t, last_t = trs[0], trs[1], trs[-1]
    for tr in trs:
        tbl.remove(tr)
    n = len(rows[0])
    total = 9638
    first = first or (3400 if n > 4 else 4200)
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


def fix(s):
    """Markdown to document text: no code marks, decimal comma as in the document, section numbers keep the dot."""
    s = s.replace('`', '').replace('**', '')
    s = re.sub(r'(\d)\.(\d)', r'\1,\2', s)
    s = re.sub(r'\b([1-5]),(\d{1,2})(\s+(?:բաժ|բաժն))', r'\1.\2\3', s)
    s = re.sub(r'(բաժին|բաժնի|բաժնում|բաժինը)\s+([1-5]),(\d{1,2})', r'\1 \2.\3', s)
    return s


def parse():
    sections, cur = {}, None
    lines = open(MD, encoding='utf-8').read().splitlines()
    i = 0
    while i < len(lines):
        ln = lines[i].rstrip()
        if ln.startswith('## '):
            title = ln[3:].strip()
            cur = sections.setdefault(title.split()[0].rstrip('.'), {'title': title, 'items': []})
        elif cur is not None and ln.startswith('|'):
            block = []
            while i < len(lines) and lines[i].startswith('|'):
                if not re.match(r'^\|[\s:|-]+\|$', lines[i]):
                    block.append([fix(c.strip()) for c in lines[i].strip().strip('|').split('|')])
                i += 1
            cur['items'].append(('table', block))
            continue
        elif cur is not None and ln:
            cur['items'].append(('para', fix(ln)))
        i += 1
    return sections


TITLES = {'5.12': ['PolitiFact 2025–2026 թեստային պնդումների արդյունքները, %'],
          '5.13': ['Ընտրովի կանխատեսում «վստահ չեմ» պատասխանով (PolitiFact 2025–2026 թեստ)'],
          '5.14': ['Առողջության թեմայի արդյունքները ոճական հուշումների հեռացումից հետո (CoAID, macro-F1, %)'],
          '5.15': ['Հայերեն մուտքի դասակարգման եղանակները (FakeNewsNet թեստ, macro-F1, %)']}

S = parse()
assert list(S) == ['5.12', '5.13', '5.14', '5.15'], list(S)
els, tno, NEW_HEADS = [], 14, []
for key in ['5.12', '5.13', '5.14', '5.15']:
    sec, titles = S[key], list(TITLES[key])
    head = clone(HEAD2, sec['title'])
    bookmark(head, '_Toc7' + key.replace('.', ''), 7000 + len(els))
    NEW_HEADS.append((sec['title'], '_Toc7' + key.replace('.', '')))
    els.append(head)
    items = sec['items']
    for k, it in enumerate(items):
        if it[0] == 'table':
            els += [clone(TCAP, f'Աղյուսակ {tno}'), clone(TTITLE, titles.pop(0)), table(it[1]), clone(AFTER_TBL)]
            tno += 1
            continue
        txt = it[1]
        nxt = items[k + 1] if k + 1 < len(items) else None
        if nxt and nxt[0] == 'table' and txt.endswith('։'):
            txt = txt[:-1] + f' (աղյուսակ {tno})։'
        lead = re.match(r'^(Սահմանափակումներ[․:]|Սահմանափակում[․:])\s*(.*)$', txt)
        els.append(clone(BODY, lead.group(2), lead.group(1)) if lead else clone(BODY, txt))
    assert not titles, key
SUMMARY_TNO = tno  # old table 14 becomes 18
NEW_TNO = tno + 1

# Summary and ethics sections move after the new ones.
set_text(E[317], '5.16. Արդյունքների ամփոփում')
set_text(E[325], '5.17. Էթիկական հարցեր և պատասխանատու կիրառում')
set_text(E[319], f'Աղյուսակ {SUMMARY_TNO}')
assert '(աղյուսակ 14)' in T(318)
set_text(E[318], T(318).replace('(աղյուսակ 14)', f'(աղյուսակ {SUMMARY_TNO})'))
for el in els:
    E[317].addprevious(el)

# A second summary table for the stage-7 experiments, after the summary text.
new_rows = [['Փորձ', 'Ելակետ', 'Արդյունք', 'Տարբերություն, տ.կ.'],
            ['PolitiFact 2025–2026, 6 դաս, macro-F1 (բաժին 5.12)', '27,58 (նախկին մոդել)', '35,53 (RoBERTa 2007–2024)', '+7,95'],
            ['Կեղծ / ճիշտ, accuracy «վստահ չեմ» 0,85 շեմով (բաժին 5.13)', '77,1 (բոլոր պնդումները)', '90,0 (պնդումների 57%-ը)', '+12,9'],
            ['CoAID, նույն երկարության մաքրված վերնագրեր, macro-F1 (բաժին 5.14)', '61,44 (միայն FakeNewsNet)', '91,82 (+ մաքրված CoAID)', '+30,38'],
            ['Հայերեն մուտք, FakeNewsNet թեստ, macro-F1 (բաժին 5.15)', '76,28 (թարգմանություն)', '77,59 (թարգմանություն + XLM-R)', '+1,31']]
anchor = E[324]
set_text(anchor, T(324) + f' Յոթերորդ փուլի լրացուցիչ փորձերի արդյունքները ամփոփված են աղյուսակ {NEW_TNO}-ում։')
for el in [clone(TCAP, f'Աղյուսակ {NEW_TNO}'), clone(TTITLE, 'Յոթերորդ փուլի լրացուցիչ փորձերի արդյունքները, %'),
           table(new_rows, first=3000), clone(AFTER_TBL)]:
    anchor.addnext(el)
    anchor = el

# Introduction, sections 4.6-4.7, ethics.
set_text(E[64], T(64) + ' Յոթերորդ փուլում հինգերորդ գլուխը լրացվել է չորս բաժնով՝ քաղաքական մոդելի թարմացումը մինչև 2026 թ. տվյալներով, «վստահ չեմ» պատասխանը, առողջության թեման (CoAID) և հայերենի ուղղակի դասակարգումը։')
set_text(E[167], T(167).replace('127 ավտոմատ թեստով', '191 ավտոմատ թեստով'))
set_text(E[159], T(159) + ' LIAR ռեժիմում 2026 թ. նոյեմբերից աշխատում է PolitiFact 2007–2026 տվյալներով ուսուցանված RoBERTa մոդելը (բաժին 5.12)։ Ինտերնետում ուղիղ որոնումը լռելյայն անջատված է և միացվում է միայն LIVE_SEARCH=1 կարգավորմամբ, որպեսզի օգտատիրոջ տեքստը չփոխանցվի արտաքին ծառայություններին։')
old_liar = '/liar հրամանով քաղաքական պնդումը գնահատվում է LIAR-ի վեց աստիճաններով։'
assert old_liar in T(170)
set_text(E[170], T(170).replace(old_liar, '/liar հրամանով քաղաքական պնդումը գնահատվում է LIAR-ի վեց աստիճաններով՝ PolitiFact 2007–2026 տվյալներով ուսուցանված RoBERTa մոդելով (բաժին 5.12)։ Բոտն ընդունում է նաև ձայնային հաղորդագրություններ։'))
set_text(E[329], T(329) + ' Ինտերնետում ուղիղ որոնումը (լուրերի և փաստաստուգումների որոնում) լռելյայն անջատված է։')

# Conclusion.
set_text(E[346], T(346).replace('127 ավտոմատ թեստով', '191 ավտոմատ թեստով'))
concl = ['Թարմ տվյալներով (PolitiFact 2007–2026, 26 084 պնդում) ուսուցանված RoBERTa-ն 2025–2026 թթ. պնդումներում նախկին մոդելին գերազանցում է 7,95 տ.կ.-ով (35,53% vs 27,58% macro-F1, ՄակՆեմար p = 0,010) և ներդրված է ծառայությունում։',
         '«Վստահ չեմ» պատասխանով մոդելը «կեղծ / ճիշտ» հարցում պատասխանում է պնդումների 57%-ին 90,0% ճշգրտությամբ (առանց շեմի՝ 77,1%), սակայն շեմը ժամանակի հետ շեղվում է, իսկ վստահությունը մասամբ հիմնված է խոսնակի նախկին գնահատականների վրա։',
         'Առողջության թեմայում (CoAID) 97,38% արդյունքը ոճական արտեֆակտ էր․ միայն ոճի երեք հատկանիշը տալիս է 91,42%։ Վերնագրերի մաքրումից հետո մոդելը նույն երկարության վերնագրերում ստանում է 91,82%, իսկ ոճի հատկանիշները՝ պատահական մակարդակ։',
         'Հայերենի ուղղակի դասակարգումը (XLM-RoBERTa, ATE-2) թարգմանությունից լավ չէ, սակայն թարգմանության և հայերեն մոդելի համադրությունը երեք seed-ով կայուն և նշանակալի բարելավում է տալիս (+1,31 տ.կ., p = 0,023)։']
anchor = E[345]
for t in concl:
    el = clone(BULLET, t)
    anchor.addnext(el)
    anchor = el
old_future = 'հայերեն պիտակավորված տվյալների հավաքածուի ստեղծումը և բազմալեզու մոդելի (օրինակ՝ XLM-RoBERTa) ուսուցումը առանց թարգմանության'
assert old_future in T(347)
set_text(E[347], T(347).replace(old_future, 'իրական հայերեն փաստաստուգումների պիտակավորված հավաքածուի ստեղծումը (թարգմանված տվյալներով հայերեն մոդելների ուսուցումն արդեն փորձարկված է, բաժին 5.15), «վստահ չեմ» շեմի պարբերական վերահաշվարկը թարմ տվյալներով'))

# References [43]-[48].
refs = ['Xu C., Kechadi M.-T. An Enhanced Fake News Detection System With Fuzzy Deep Learning // IEEE Access. – 2024. – Vol. 12. (LIAR2 հավաքածու)',
        'Geifman Y., El-Yaniv R. Selective Classification for Deep Neural Networks // Advances in Neural Information Processing Systems 30. – 2017.',
        'Wilson E. B. Probable Inference, the Law of Succession, and Statistical Inference // Journal of the American Statistical Association. – 1927. – Vol. 22, No. 158. – P. 209–212.',
        'Cui L., Lee D. CoAID: COVID-19 Healthcare Misinformation Dataset // arXiv:2006.00885. – 2020.',
        'Conneau A., Khandelwal K., Goyal N. et al. Unsupervised Cross-lingual Representation Learning at Scale // Proceedings of ACL 2020. – P. 8440–8451.',
        'Metric AI. Armenian Text Embeddings 2 (armenian-text-embeddings-2-base). Հասանելի է՝ https://huggingface.co/Metric-AI/armenian-text-embeddings-2-base']
anchor = E[BIB]
for r in refs:
    el = clone(BIB, r)
    anchor.addnext(el)
    anchor = el

# Table of contents: entries for 5.12-5.15, renamed 5.16-5.17, page numbers from an optional JSON
# ({"heading text": page}) produced by tools/toc_pages.py from a rendered PDF.
W_ = qn('w:t')
toc = d.element.body.find(qn('w:sdt')).find(qn('w:sdtContent'))
entries = toc.findall(qn('w:p'))
ptext = lambda p: ''.join(x.text or '' for x in p.iter(W_))
old512 = next(p for p in entries if ptext(p).startswith('5.12.'))
old513 = next(p for p in entries if ptext(p).startswith('5.13.'))
for title, bm in NEW_HEADS:
    e = copy.deepcopy(old512)
    e.find(qn('w:hyperlink')).set(qn('w:anchor'), bm)
    e.find(qn('w:hyperlink')).find(qn('w:r')).find(W_).text = title
    for it in e.iter(qn('w:instrText')):
        it.text = re.sub(r'_Toc\d+', bm, it.text)
    old512.addprevious(e)
old512.find(qn('w:hyperlink')).find(qn('w:r')).find(W_).text = '5.16. Արդյունքների ամփոփում'
old513.find(qn('w:hyperlink')).find(qn('w:r')).find(W_).text = '5.17. Էթիկական հարցեր և պատասխանատու կիրառում'
pages_file = sys.argv[1] if len(sys.argv) > 1 else None
if pages_file and os.path.exists(pages_file):
    pages = json.load(open(pages_file, encoding='utf-8'))
    for p in toc.findall(qn('w:p')):
        title = p.find(qn('w:hyperlink'))
        if title is None:
            continue
        name = title.find(qn('w:r')).find(W_).text
        if name in pages:
            ts = [t for t in title.iter(W_)]
            ts[-1].text = str(pages[name])  # cached PAGEREF result is the last text run
d.save(DST)
print('saved', DST, '| new tables 14 ..', tno - 1, '| summary', SUMMARY_TNO, '| stage-7 table', NEW_TNO)
