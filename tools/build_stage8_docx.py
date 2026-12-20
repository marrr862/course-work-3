"""Builds 'Կուրսային աշխատանք 3 (փուլ 8).docx' from the stage-7 version.

Adds four sections that gather in one place what the defence asks for by name, before the summary:
5.16 training (Ուսուցում), 5.17 metrics (Չափանիշներ), 5.18 evaluation (Գնահատում), 5.19 comparison (Համեմատություն),
with six tables built from the result files in reports/. The summary and ethics sections become 5.20-5.21 and the
summary tables 18-19 become 24-25. Formatting is cloned from paragraphs and tables already in the document.

    PYTHONPATH=<dir with python-docx> .venv/bin/python tools/build_stage8_docx.py
The table of contents is a Word field: update it in Word (right click -> Update field) after building.
"""
import copy
import re
import docx
from docx.oxml.ns import qn
from docx.text.paragraph import Paragraph

ROOT = '/Users/macbook/Desktop/FakeNewsNet-master/practical/'
SRC = ROOT + 'deliverables/Կուրսային աշխատանք 3 (փուլ 7).docx'
DST = ROOT + 'deliverables/Կուրսային աշխատանք 3 (փուլ 8).docx'
d = docx.Document(SRC)
E = list(d.element.body.iterchildren())
T = lambda i: Paragraph(E[i], d).text

HEAD2, BODY, TCAP, TTITLE, TBL, AFTER_TBL = 352, 353, 354, 355, 356, 357
assert T(352) == '5.16. Արդյունքների ամփոփում' and T(364).startswith('5.17. Էթիկական')
assert T(354) == 'Աղյուսակ 18' and T(360) == 'Աղյուսակ 19' and E[356].tag == qn('w:tbl')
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
        b.getparent().remove(b)
    return set_text(el, text, bold_lead) if text is not None else el


def bookmark(p_el, name, bid):
    start = p_el.makeelement(qn('w:bookmarkStart'), {qn('w:id'): str(bid), qn('w:name'): name})
    end = p_el.makeelement(qn('w:bookmarkEnd'), {qn('w:id'): str(bid)})
    runs = p_el.findall(qn('w:r'))
    runs[0].addprevious(start)
    runs[-1].addnext(end)


def table(rows, first=None):
    tbl = copy.deepcopy(E[TBL])
    trs = tbl.findall(qn('w:tr'))
    head_t, body_t, last_t = trs[0], trs[1], trs[-1]
    for tr in trs:
        tbl.remove(tr)
    n = len(rows[0])
    total = 9638
    if isinstance(first, list):  # explicit column widths
        widths = first + [total - sum(first)]
    else:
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


# ---------------------------------------------------------------- content (numbers from reports/, see the comments)
TNO = 18
SECTIONS = [
    ('5.16. Մոդելների ուսուցում (Training)', [
        ('p', 'Այս և հաջորդ երեք բաժինները մեկ տեղում ամփոփում են մոդելների ուսուցումը, գնահատման չափանիշները, '
              'գնահատման կարգը և մոդելների համեմատությունը։ Մանրամասները ներկայացված են բաժիններ 1.8, 2.3, 4.2–4.3 և 5.1–5.15-ում։'),
        ('p', 'Բոլոր մոդելները ուսուցանվել են միայն ուսուցման բազմության վրա։ Դասական մոդելները (TF-IDF + լոգիստիկ ռեգրեսիա, '
              'Complement Naive Bayes, Linear SVM) ուսուցանվել են scikit-learn գրադարանով՝ դասերի հավասարակշռված կշիռներով, իսկ '
              'կանոնարկման C պարամետրն ընտրվել է վավերացման macro-F1-ով։'),
        ('p', 'Տրանսֆորմերները լրացուցիչ ուսուցանվել են (fine-tuning) PyTorch և Hugging Face Transformers գրադարաններով՝ '
              'Apple M4 պրոցեսորի գրաֆիկական միջուկի (MPS) վրա։ Ուսուցման պարամետրերը բոլոր տրանսֆորմերների համար նույնն են․ '
              'AdamW օպտիմալացում, ուսուցման արագություն 2·10⁻⁵, weight decay 0,01, գծային ժամանակացույց՝ առաջին 10% քայլերում '
              'ջերմացմամբ (warm-up), խմբաքանակի չափ 32, գրադիենտի նորմի սահմանափակում 1,0, առավելագույնը 4 էպոխ։ Կորստի ֆունկցիան '
              'կշռված խաչաձև էնտրոպիան է, որտեղ k դասի կշիռը √(N / (K·Nₖ)) է՝ փոքր դասը (կեղծ լուրերը) չանտեսելու համար։'),
        ('p', 'Ամեն էպոխից հետո հաշվարկվում է վավերացման macro-F1-ը, պահպանվում է լավագույն էպոխի մոդելը, իսկ ուսուցումը '
              'դադարեցվում է, եթե երկու էպոխ անընդմեջ բարելավում չկա (early stopping)։ Փուլ 4-ի մետա-մոդելը (լոգիստիկ ռեգրեսիա '
              'բաղադրիչների հավանականությունների վրա) և որոշման շեմն ընտրվել են վավերացման բազմության 5-ապատիկ խաչաձև '
              'ստուգմամբ։ Ուսուցված տրանսֆորմերները ներկայացված են աղյուսակ {t}-ում։'),
        ('t', 'Տրանսֆորմերների ուսուցումը (լավագույն էպոխը և վավերացման macro-F1-ը)', [
            ['Մոդել և տվյալներ', 'Մուտք', 'Առավ. երկարություն (տոկեն)', 'Էպոխ (լավագույն)', 'Րոպե / էպոխ', 'Վավերացման macro-F1, %'],
            # reports/v3/fakenewsnet_training_history.json, reports/v4/*_history.json
            ['RoBERTa-base, FakeNewsNet (փուլ 3)', 'վերնագիր', '96', '4 (2)', '5,4', '80,74'],
            ['ELECTRA-base, FakeNewsNet (փուլ 4)', 'վերնագիր', '96', '4 (3)', '5,7', '80,41'],
            ['RoBERTa-base, FakeNewsNet (փուլ 4)', 'վերնագիր + հղում', '96', '4 (3)', '12,5', '83,26'],
            ['RoBERTa-base, LIAR (փուլ 4)', 'պնդում + խոսնակ', '128', '4 (3)', '29,6', '29,44'],
            # reports/politifact2026/politifact2026_rb_meta_history.json
            ['RoBERTa-base, PolitiFact 2007–2024', 'պնդում + խոսնակ + համատեքստ', '128', '4 (4)', '13,6', '36,59'],
            # reports/armenian/*_history.json
            ['XLM-RoBERTa-base, հայերեն + անգլերեն', 'վերնագիր', '96', '4 (3)', '12,9', '76,19'],
            ['ATE-2-base, հայերեն', 'վերնագիր', '96', '4 (3)', '7,0', '76,14'],
            # reports/coaid/fnn_coaid_plain_rb_title_history.json
            ['RoBERTa-base, FakeNewsNet + CoAID', 'մաքրված վերնագիր', '96', '4 (2)', '7,0', '83,20']], [2900, 2300, 1150, 1150, 900]),
    ]),
    ('5.17. Գնահատման չափանիշներ (Metrics)', [
        ('p', 'Գնահատման համար օգտագործվել են շփոթության մատրիցից ստացվող չափանիշները (բաժին 1.8)․ ճշգրտություն '
              'accuracy = (TP + TN) / N, ճշտություն precision = TP / (TP + FP), ամբողջականություն recall = TP / (TP + FN) և '
              'F1 = 2·P·R / (P + R)։ Հիմնական չափանիշը macro-F1-ն է՝ դասերի F1 արժեքների միջինը։ Այն ընտրվել է, քանի որ '
              'FakeNewsNet-ում լուրերի 76%-ն իրական է, և «միշտ իրական» պատասխանող մոդելը կստանա 76% accuracy, բայց ընդամենը '
              '43% macro-F1։'),
        ('p', 'Լրացուցիչ օգտագործվել են․ balanced accuracy (դասերի recall-ների միջինը), 95% վստահության միջակայքը՝ թեստային '
              'բազմության bootstrap վերընտրությամբ, ՄակՆեմարի թեստը՝ երկու մոդելի սխալների տարբերության նշանակալիության համար '
              '(Հոլմի ուղղմամբ՝ բազմակի համեմատությունների դեպքում), և LIAR-ի համար՝ նաև երկդասային («կեղծ / ճիշտ») accuracy։'),
        ('p', 'Աշխատող համակարգի (փուլ 4) բոլոր չափանիշները FakeNewsNet-ի թեստային բազմության վրա ներկայացված են աղյուսակ {t}-ում, '
              'իսկ շփոթության մատրիցը՝ աղյուսակ {t1}-ում։ Կեղծ դասում recall-ը (68–71%) ավելի ցածր է, քան իրական դասում (91–95%)․ '
              'մոդելը ավելի հաճախ բաց է թողնում կեղծ լուրը, քան իրականը համարում կեղծ։'),
        # reports/v4/fakenewsnet_v4_*_test_fake_proba.npy with thresholds 0.33 / 0.47 (fakenewsnet_v4_deployed_metrics.json)
        ('t', 'Փուլ 4-ի չափանիշները ըստ դասերի (FakeNewsNet թեստ, n = 3 239), %', [
            ['Մոդել և դաս', 'Precision', 'Recall', 'F1', 'Քանակ'],
            ['Վերնագիր․ կեղծ', '71,19', '70,73', '70,96', '779'],
            ['Վերնագիր․ իրական', '90,75', '90,93', '90,84', '2 460'],
            ['Վերնագիր․ macro միջին (accuracy 86,08)', '80,97', '80,83', '80,90', '3 239'],
            ['Վերնագիր + հղում․ կեղծ', '81,92', '68,04', '74,33', '779'],
            ['Վերնագիր + հղում․ իրական', '90,39', '95,24', '92,76', '2 460'],
            ['Վերնագիր + հղում․ macro միջին (accuracy 88,70)', '86,16', '81,64', '83,54', '3 239']]),
        ('t', 'Փուլ 4-ի շփոթության մատրիցը (FakeNewsNet թեստ)', [
            ['Իրական պիտակ', 'Կանխատեսում՝ կեղծ (վերնագիր)', 'Կանխատեսում՝ իրական (վերնագիր)', 'Կանխատեսում՝ կեղծ (+ հղում)', 'Կանխատեսում՝ իրական (+ հղում)'],
            ['Կեղծ (779)', '551 (TP)', '228 (FN)', '530 (TP)', '249 (FN)'],
            ['Իրական (2 460)', '223 (FP)', '2 237 (TN)', '117 (FP)', '2 343 (TN)']], 1838),
    ]),
    ('5.18. Գնահատման կարգը (Evaluation)', [
        ('p', 'Յուրաքանչյուր հավաքածու բաժանվել է երեք չհատվող մասի (աղյուսակ {t})։ Գնահատումն իրականացվել է հետևյալ կանոններով․'),
        ('p', '1) TF-IDF բառարանները, IDF կշիռները և բոլոր հատկանիշները հաշվարկվում են միայն ուսուցման բազմությունից։ '
              '2) Մոդելը, էպոխը, պարամետրերը, համադրության կշիռները և որոշման շեմը ընտրվում են միայն վավերացման բազմությամբ։ '
              '3) Թեստային բազմությունը օգտագործվում է միայն վերջնական գնահատման համար։ 4) Կրկնվող և հակասող պիտակներով '
              'տեքստերը հեռացվել են մինչև բաժանումը, որպեսզի նույն վերնագիրը չհայտնվի և՛ ուսուցման, և՛ թեստի մեջ։'),
        ('p', 'Արդյունքների հուսալիությունը ստուգվել է չորս եղանակով․ ժամանակային բաժանմամբ (ուսուցում հին, թեստ՝ նոր '
              'տվյալներով, բաժիններ 5.7 և 5.12), վիճակագրական թեստերով (բաժին 5.9), երեք տարբեր seed-ով կրկնված ուսուցմամբ '
              '(բաժին 5.10) և տվյալների արտեֆակտների աուդիտով (սոցիալական համատեքստի ամսաթվեր՝ բաժին 5.7, CoAID-ի ոճ՝ բաժին 5.14)։ '
              'PolitiFact 2007–2026 և CoAID թեստերը ամբողջովին «կույր» են․ դրանք չեն օգտագործվել մոդելի որևէ ընտրության համար։'),
        ('t', 'Տվյալների բաժանումը', [
            ['Հավաքածու', 'Ուսուցում', 'Վավերացում', 'Թեստ', 'Բաժանման եղանակ'],
            ['FakeNewsNet', '15 111', '3 238', '3 239', 'պատահական, 70 / 15 / 15'],
            ['LIAR', '10 212', '1 277', '1 262', 'հեղինակների պաշտոնական բաժանում (մաքրումից հետո)'],
            ['PolitiFact 2007–2026', '25 209', '452', '423', 'ըստ ժամանակի․ մինչև 2024 / 2025 առաջին կես / 07.2025–11.2026'],
            ['CoAID', '3 598', '771', '771', 'պատահական, 70 / 15 / 15']], [2100, 1250, 1350, 1000]),
    ]),
    ('5.19. Մոդելների համեմատություն (Comparison)', [
        ('p', 'Աղյուսակ {t}-ում համեմատված են բոլոր հիմնական մոդելները FakeNewsNet-ի նույն թեստային բազմության վրա, իսկ '
              'աղյուսակ {t1}-ում՝ քաղաքական պնդումների մոդելները։ Բոլոր մոդելների համար շեմն ընտրվել է վավերացման բազմությամբ։'),
        # reports/fakenewsnet/test_metrics.json, reports/llm/llm_results.csv, reports/v4, reports/v5/fakenewsnet_v5_results.csv
        ('t', 'Մոդելների համեմատություն FakeNewsNet թեստում, %', [
            ['Մոդել', 'Accuracy', 'Precision (macro)', 'Recall (macro)', 'Macro-F1'],
            ['Մեծամասնական դաս («միշտ իրական»)', '75,95', '37,97', '50,00', '43,17'],
            ['Zero-shot NLI (MiniLM, առանց ուսուցման)', '64,46', '51,71', '51,74', '51,72'],
            ['LLM Qwen3 8B, few-shot', '73,82', '63,94', '63,64', '63,78'],
            ['TF-IDF + լոգիստիկ ռեգրեսիա (փուլ 0)', '82,37', '75,91', '77,91', '76,79'],
            ['Փուլ 4․ տրանսֆորմերներ + մետա-մոդել, վերնագիր', '86,08', '80,97', '80,83', '80,90'],
            ['Փուլ 4․ վերնագիր + հղում', '88,70', '86,16', '81,64', '83,54'],
            ['Փուլ 5․ վերնագիր + հղում + տարածում (առաջին 24 ժ)', '92,47', '89,74', '89,60', '89,67']], 3800),
        # reports/v4/liar_v4_results.csv, reports/llm/llm_results.csv, reports/politifact2026/RESULTS_RU.md
        ('t', 'Քաղաքական պնդումների մոդելների համեմատություն (6 դաս), %', [
            ['Մոդել', 'Թեստ', 'Accuracy', 'Macro-F1'],
            ['LLM Qwen3 8B, zero-shot + տրամաչափում', 'LIAR', '21,79', '21,64'],
            ['TF-IDF + լոգիստիկ ռեգրեսիա', 'LIAR', '24,96', '24,90'],
            ['Փուլ 4․ RoBERTa + խոսնակի տվյալներ', 'LIAR', '28,61', '28,87'],
            ['Նախկին մոդել (LIAR 2007–2016)', 'PolitiFact 2025–2026', '34,8', '27,58'],
            ['TF-IDF + LR (2007–2024)', 'PolitiFact 2025–2026', '38,1', '29,26'],
            ['RoBERTa-base (2007–2024)', 'PolitiFact 2025–2026', '42,6', '35,53']], [3900, 2600, 1500]),
        ('p', 'Համեմատությունից հետևում է․ 1) բոլոր ուսուցված մոդելները զգալիորեն գերազանցում են առանց ուսուցման մոդելներին '
              '(NLI, LLM), 2) դասական մոդելից տրանսֆորմերների անցումը տալիս է +4,1 տ.կ. (ՄակՆեմար p < 0,001), 3) ամենամեծ աճը '
              'տալիս է լրացուցիչ տեղեկատվությունը՝ հղումը (+2,6 տ.կ.) և տարածումը (+6,1 տ.կ.), 4) քաղաքական պնդումներում '
              'թարմ տվյալներով ուսուցանված RoBERTa-ն լավագույնն է (+7,95 տ.կ. նախկին մոդելի համեմատ, p = 0,010), իսկ LIAR-ի '
              '28,87%-ը համադրելի է գրականության 27–30%-ի հետ (բաժին 5.2)։'),
    ]),
]

els, heads = [], []
for title, items in SECTIONS:
    head = clone(HEAD2, title)
    bm = '_Toc8' + title.split()[0].replace('.', '')
    bookmark(head, bm, 8000 + len(els))
    heads.append((title, bm))
    els.append(head)
    refs = {'t': TNO, 't1': TNO + 1}
    for it in items:
        if it[0] == 'p':
            els.append(clone(BODY, it[1].format(**refs) if '{' in it[1] else it[1]))
        else:
            first = it[3] if len(it) > 3 else None
            els += [clone(TCAP, f'Աղյուսակ {TNO}'), clone(TTITLE, it[1]), table(it[2], first), clone(AFTER_TBL)]
            TNO += 1
SUMMARY1, SUMMARY2 = TNO, TNO + 1  # 24, 25

# Summary and ethics move after the new sections; their table numbers and references follow.
set_text(E[352], '5.20. Արդյունքների ամփոփում')
set_text(E[364], '5.21. Էթիկական հարցեր և պատասխանատու կիրառում')
set_text(E[354], f'Աղյուսակ {SUMMARY1}')
set_text(E[360], f'Աղյուսակ {SUMMARY2}')
fixed = 0
for i in range(352, 364):
    if E[i].tag != qn('w:p'):
        continue
    t = T(i)
    if '(աղյուսակ 18)' in t or 'աղյուսակ 19-ում' in t:
        set_text(E[i], t.replace('(աղյուսակ 18)', f'(աղյուսակ {SUMMARY1})').replace('աղյուսակ 19-ում', f'աղյուսակ {SUMMARY2}-ում'))
        fixed += 1
assert fixed == 2, fixed
for el in els:
    E[352].addprevious(el)

# Introduction: one sentence about the new sections.
intro = next(i for i in range(40, 90) if E[i].tag == qn('w:p') and 'Յոթերորդ փուլում հինգերորդ գլուխը' in T(i))
set_text(E[intro], T(intro) + ' Ութերորդ փուլում ավելացվել են բաժիններ 5.16–5.19, որոնք մեկ տեղում ներկայացնում են '
                                'ուսուցումը, գնահատման չափանիշները, գնահատման կարգը և մոդելների համեմատությունը։')

# Table of contents.
W_ = qn('w:t')
toc = d.element.body.find(qn('w:sdt')).find(qn('w:sdtContent'))
entries = toc.findall(qn('w:p'))
ptext = lambda p: ''.join(x.text or '' for x in p.iter(W_))
old16 = next(p for p in entries if ptext(p).startswith('5.16.'))
old17 = next(p for p in entries if ptext(p).startswith('5.17.'))
for title, bm in heads:
    e = copy.deepcopy(old16)
    e.find(qn('w:hyperlink')).set(qn('w:anchor'), bm)
    e.find(qn('w:hyperlink')).find(qn('w:r')).find(W_).text = title
    for it in e.iter(qn('w:instrText')):
        it.text = re.sub(r'_Toc\d+', bm, it.text)
    old16.addprevious(e)
old16.find(qn('w:hyperlink')).find(qn('w:r')).find(W_).text = '5.20. Արդյունքների ամփոփում'
old17.find(qn('w:hyperlink')).find(qn('w:r')).find(W_).text = '5.21. Էթիկական հարցեր և պատասխանատու կիրառում'
d.save(DST)
print('saved', DST, '| new tables 18 ..', SUMMARY1 - 1, '| summary tables', SUMMARY1, SUMMARY2)
