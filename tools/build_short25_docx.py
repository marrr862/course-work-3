"""Builds the coursework of at most 25 pages from the 30-page docx by removing repeated text and two repeated tables.

Formatting follows the current university guide (margins 2.5/2/3/1 cm, 12 pt, spacing 1.5, references in alphabetical
order); secondary references are
dropped and the rest renumbered. Paragraph numbers refer to the
30-page docx (checked by the asserts in cut/rewrite). Afterwards update the table of contents in Word.

    <python with python-docx> tools/build_short25_docx.py
"""
from pathlib import Path
import re
import docx
from docx.oxml.ns import qn
from docx.shared import Cm
import assignment_page

FOLDER = Path(__file__).resolve().parents[1] / 'deliverables'
SRC, DST = FOLDER / 'Կուրսային աշխատանք 3 (կրճատ).docx', FOLDER / 'Կուրսային աշխատանք 3 (25 էջ).docx'
d = docx.Document(SRC)
P, T = list(d.paragraphs), list(d.tables)


def set_text(p, text):
    assert not p._p.findall('.//' + qn('m:oMath')), p.text
    assert len({(r.bold, r.italic, r.font.size, r.font.superscript, r.font.subscript) for r in p.runs if r.text}) == 1, p.text
    first, *rest = p.runs
    first.text = text
    for r in rest:
        r._r.getparent().remove(r._r)


def cut(i, *parts):
    """Remove (or, for a pair, replace) exact fragments of paragraph i."""
    text = P[i].text
    for part in parts:
        old, new = part if isinstance(part, tuple) else (part, '')
        assert text.count(old) == 1, (i, old)
        text = text.replace(old, new)
    set_text(P[i], text.strip())


def drop(*items):
    for x in items:
        x = x._p if hasattr(x, '_p') else x._tbl
        x.getparent().remove(x)


for section in d.sections:
    section.top_margin, section.bottom_margin, section.left_margin, section.right_margin = Cm(2.5), Cm(2), Cm(3), Cm(1)
# Introduction (the guide asks for the object, the subject and the method)
cut(51, ('Համակարգը համատեղում է տեքստերի դասակարգումը, նախկինում ստուգված պնդումների որոնումը և նոր պնդումների համադրումը աղբյուրային տեղեկությունների հետ։',
         'Հետազոտության օբյեկտը լուրերի վերնագրերն ու քաղաքական պնդումներն են, առարկան՝ դրանց հավաստիության ավտոմատ գնահատումը և ճշգրտումը, իսկ մեթոդը՝ մեքենայական ուսուցումը, աղբյուրների որոնումը և արդյունքների վիճակագրական ստուգումը։'))
cut(50, ' Դրանց շնորհիվ նորությունները հասանելի են դառնում կարճ ժամանակում և կարող են տարածվել մեծ լսարանի շրջանում։')
cut(52, 'ուսումնասիրել կեղծ լուրերի հայտնաբերման և փաստաստուգման առանձնահատկությունները, ')
cut(53, ('տվյալների նախնական մշակումը և հատկանիշների դուրս բերումը', 'տվյալների մշակումը և հատկանիշները'),
    ('մոդելների և համակարգի իրականացումը', 'համակարգի իրականացումը'),
    ('գնահատումը, այդ թվում՝ 2025–2026 թթ. քաղաքական պնդումների, առողջության թեմայի և հայերեն մուտքի լրացուցիչ փորձերը', 'գնահատումը և արդյունքները'),
    ('կոդը, տվյալների բաժանումները և արդյունքները', 'կոդը և արդյունքները'))
# Chapter 1
cut(58, ' Սկզբնական մոդելներում մուտքը միայն պնդման տեքստն է, իսկ հաջորդ փուլերում ավելացվում են խոսնակի մետատվյալները և պատմությունը՝ հաշվարկված միայն ուսուցման բազմությունից։')
cut(56, ' Աշխատանքում երկու եղանակն էլ իրականացված են և համադրված մեկ համակարգում։', (' Խնդիրը լուծվում է երկու եղանակով։ Տեքստային', ' Տեքստային'))
cut(59, ('Հիմնական մուտքը վերնագիրն է, իսկ լրացուցիչ օգտագործվում են հղումը և տարածման ժամանակային հատկանիշները։ Հոդվածների ամբողջական տեքստը չի օգտագործվում։',
         'Մուտքը վերնագիրն է, լրացուցիչ՝ հղումը և տարածման ժամանակը․ հոդվածների ամբողջական տեքստը չի օգտագործվում։'))
cut(60, ' (ընդամենը 26 084 պնդում)')
cut(65, ' (TF-IDF + լոգիստիկ ռեգրեսիա և լրացուցիչ ուսուցված MiniLM, դրանց համադրություն)')
cut(67, ('Մեքենայական ուսուցման մոդելները աշխատում են թվային վեկտորների հետ, ուստի տեքստը պետք է փոխակերպվի վեկտորի։ Աշխատանքում կիրառված հիմնական եղանակը',
         'Տեքստը թվային վեկտորի փոխակերպելու հիմնական եղանակը'))
cut(69, (' Բառերի մեծ քանակով կրկնվելու ազդեցությունը մեղմելու համար կիրառվել է', ' Կիրառվել է'))
FIGURE = d.inline_shapes[1]                      # system diagram: 12.5 -> 11.3 cm wide, same proportions
FIGURE.width, FIGURE.height = (int(x * .905) for x in (FIGURE.width, FIGURE.height))
cut(78, ' (fine-tuning) տվյալ խնդրի վրա', ' Դրանց վերջին շերտի ներկայացումը փոխանցվում է (5) բանաձևի softmax շերտին։')
cut(62, ' Երկու ուղին էլ հասանելի են վեբ ծառայության և Telegram բոտի միջոցով։')
cut(79, (' Ճշտությունը (precision) ցույց է տալիս, թե կանխատեսված դրականներից որքանն են իրականում դրական, իսկ ամբողջականությունը (recall)՝ իրական դրականներից որքանն են հայտնաբերվել։',
         ' Դրանցով հաշվարկվում են ճշտությունը (precision) և ամբողջականությունը (recall), որոնց բանաձևերը բերված են 4.9 բաժնում։'))
cut(82, ('ընդհանուր ճշգրտությունը (accuracy)', 'accuracy-ն'), ('կարող է մոլորեցնող լինել․ օրինակ, FakeNewsNet-ում բոլոր լուրերը «իրական» համարող մոդելը կստանա մոտ 76% accuracy, բայց ոչ մի կեղծ լուր չի հայտնաբերի։ Հետևաբար հիմնական չափանիշ է ընտրվել',
         'կարող է մոլորեցնող լինել, ուստի հիմնական չափանիշն է'),
    ('արժեքների չկշռված միջինը', 'արժեքների միջինը'))
# Chapter 2 (the splitting rules are stated once, in 4.10)
drop(P[91])
cut(86, ' (օրինակ՝ &amp;)')
cut(93, ' Բառազույգերը թույլ են տալիս հաշվի առնել այնպիսի կապակցություններ, ինչպիսիք են «breaking news», «just in», «you won\'t believe»։')
cut(94, (' Նիշային հատկանիշները ներառում են կետադրության օրինաչափությունները, անունների և բառերի մասերը, ինչպես նաև հազվադեպ բառերի ձևերը, որոնք բառային բառարանում բացակայում են։',
         ' Դրանք ներառում են կետադրության օրինաչափությունները և հազվադեպ բառերի մասերը։'),
    ' Երկու ներկայացումները միացվում են մեկ նոսր (sparse) մատրիցի մեջ։')
cut(87, ('Հակառակ դեպքում նույն վերնագիրը կհայտնվեր և՛ ուսուցման, և՛ թեստային բազմություններում (տվյալների արտահոսք)։', 'Դա կանխում է տվյալների արտահոսքը ուսուցումից թեստ։'))
cut(97, ('Սկզբնական ֆայլերում առկա խոսնակի «վարկային պատմության» հաշվիչները ներառում են նաև ընթացիկ պնդման պիտակը, ինչը թեստի ժամանակ արտահոսքի աղբյուր է, ուստի',
         'Սկզբնական ֆայլերի խոսնակի պատմության հաշվիչները ներառում են նաև ընթացիկ պնդման պիտակը (արտահոսք), ուստի'))
cut(96, '․ մուտքի առավելագույն երկարությունը 64–128 տոկեն է', ' (օրինակ՝ «hollywoodlife.com celebrity wedding»)')
cut(99, ' Լրացուցիչ ավելացվում է ln(1 + n(s)) արժեքը, որը ցույց է տալիս, թե որքան տեղեկություն կա խոսնակի մասին։')
cut(100, ' Թվիթների բովանդակությունը և օգտատերերի տվյալները չեն ներբեռնվել։', ('՝ թվիթների քանակը, տարածման տևողությունը, հաջորդական թվիթների միջև ընդմիջման մեդիանը, թվիթների 50%-ի և 90%-ի հավաքման ժամանակը, առաջին 1, 6, 24 և 168 ժամում թվիթների քանակն ու մասնաբաժինը և պոռթկումայնության գործակիցը',
          ', այդ թվում՝ թվիթների քանակը, տարածման տևողությունը և առաջին ժամերի ակտիվությունը'))
# Chapter 3
cut(103, ' Բոլոր կշիռները, շեմերը և ռեգուլյարացման պարամետրերը ընտրվել են միայն վավերացման macro-F1-ով։')
cut(104, ' (125 մլն պարամետր, 4 դարաշրջան, AdamW, ուսուցման արագություն 2·10⁻⁵)')
cut(113, ' Առաջարկվող ուղղումը աղբյուրի բառացի նախադասությունն է՝ հղումով և ստացման ժամանակով։')
cut(117, ' Բոլոր թեստերը հաջողությամբ անցնում են։')
# Chapter 4
cut(122, ' Որոշման շեմերը և համադրության կշիռները ընտրվել են միայն վավերացման բազմությամբ։')
cut(132, ', ընդ որում խոսնակի պատմությունը հաշվարկվել է առանց թեստային պիտակների արտահոսքի')
cut(150, ', իսկ նույն թարմ տվյալներով TF-IDF մոդելը տալիս է ընդամենը 1,7 տ.կ. աճ')
cut(158, ' Տարբերությունը հաշվարկված է ծառայության ներկայիս ուղու (հայերեն → NLLB → փուլ 4) համեմատ։')
cut(189, ('Սոցիալական համատեքստի համար օգտագործվել են միայն թվիթների նույնացուցիչներից ստացված ժամանակները, բոտը', 'Թվիթների բովանդակությունը չի ներբեռնվել, բոտը'))
cut(157, ' Այսպիսով, CoAID-ի հետ աշխատելիս վերնագրերի մաքրումը պարտադիր է, իսկ 97%-ը ուռճացված գնահատական է։')
cut(162, ('իսկ իրական հայերեն փաստաստուգումներով թեստ կազմել չհաջողվեց․ FIP.am կայքը պաշտպանված է ավտոմատ հարցումներից, իսկ Media.am-ում վճռով նյութերը մոտ 60-ն են, և դրանց մեջ «ճիշտ» վճիռ չկա։',
          'իսկ իրական հայերեն փաստաստուգումներով բավարար թեստ կազմել չհաջողվեց։'))
cut(169, ' Լրացուցիչ հաշվարկվել են 95% վստահության միջակայքը (bootstrap) և ՄակՆեմարի թեստը։')
cut(126, ' Հիմնական թույլ կողմը բաց թողնված կեղծ լուրերն են․ թեստում փուլ 4-ը բաց է թողել 249 կեղծ լուր և տվել 117 սխալ ահազանգ։', ' Միայն վերնագրով macro-F1-ը 80,90% է։',
    ' Կեղծ դասի precision-ը փուլ 1-ի 71,93%-ից աճել է 81,92%, այսինքն իրական լուրերի սխալ ահազանգերը զգալիորեն նվազել են։')
cut(150, ' Այս մոդելը 2026 թ. նոյեմբերի 29-ից աշխատում է ծառայությունում։')
cut(146, ('LIAR-ը ընդգրկում է 2007–2016 թթ. պնդումները։ Համակարգի քաղաքական մոդելը', 'Քաղաքական մոդելը'))
cut(151, ' (validation-ում այն թողնում էր պատասխանների 80%-ը)', ('Քանի որ վեցդասային խնդրում լավագույն մոդելն էլ սխալվում է դեպքերի մեծ մասում, ստուգվել է', 'Ստուգվել է նաև'))
cut(164, 'Բոլոր մոդելները ուսուցանվել են միայն ուսուցման բազմության վրա։ ')
cut(174, ' (աղյուսակ 10)', ' Արդյունքները լրացուցիչ ստուգվել են ժամանակային բաժանմամբ, վիճակագրական թեստերով, երեք seed-ով և տվյալների արտեֆակտների աուդիտով (բաժիններ 4.4–4.7)։', (' Կրկնվող տեքստերը հեռացվել են մինչև բաժանումը։',
    ' Կրկնվող տեքստերը հեռացվել են մինչև բաժանումը։ CoAID-ը բաժանվել է պատահականորեն (3 598 / 771 / 771), մյուսները՝ ըստ աղյուսակ 1-ի և 4.6 բաժնի։'))
drop(P[175], P[176], T[10], P[177])
cut(179, ('Աղյուսակ 11-ում', 'Աղյուսակ 10-ում'),
    ' Քաղաքական պնդումներում (6 դաս, macro-F1) LIAR-ում LLM-ը ստանում է 21,64%, TF-IDF-ը՝ 24,90%, RoBERTa-ն՝ 28,87%, իսկ PolitiFact 2025–2026 թեստում թարմ տվյալներով ուսուցանված RoBERTa-ն՝ 35,53% (նախկին մոդելը՝ 27,58%)։')
cut(180, ('Աղյուսակ 11', 'Աղյուսակ 10'))
cut(183, ('Արդյունքների ամփոփում և էթիկական հարցեր', 'Էթիկական հարցեր'))
drop(P[184], P[185], P[186], T[12], P[187], P[188])
# Conclusion: two spare lines, so another copy of Word does not push it to a new page
cut(196, ('8 միլիարդ պարամետրանոց տեղային LLM-ին', 'տեղային LLM-ին'))
cut(199, ', «վստահ չեմ» շեմի պարբերական վերահաշվարկը')
cut(155, 'CoAID, ')
for row in T[6].rows[:-1]:                       # keep table 6 on one page
    for cell in row.cells:
        for p in cell.paragraphs:
            p.paragraph_format.keep_with_next = True
P[154].paragraph_format.keep_with_next = P[155].paragraph_format.keep_with_next = True
# References: drop the secondary ones (background and statistics, one passing citation each), renumber the rest.
# Kept: the sources named in the assignment, and every dataset, model and result the work uses or compares with.
DROPPED = {2, 9, 10, 14, 16, 20, 21, 32, 34, 36, 37, 38, 39, 40, 41, 42, 43, 44}  # 32 (Redis) is merged into 31 (Kafka)
FIRST_REFERENCE, REFERENCES = 201, 46
# Papers with full bibliographic data need no link.
for n in (1, 5, 6, 18, 28, 29):
    cut_reference = P[FIRST_REFERENCE + n - 1]
    set_text(cut_reference, re.sub(r'(?: (?:API|Botometer)՝)? https?://\S+$', '', cut_reference.text))
# Shorter records: "et al." after three authors and short conference names (same style as the other records).
for n, old, new in ((4, 'Christodoulopoulos C., Mittal A.', 'Christodoulopoulos C. et al.'), (28, 'Li C., Tremayne M.', 'Li C. et al.'),
                    (29, 'Davis C. A., Menczer F., Flammini A.', 'Davis C. A. et al.'),
                    (19, 'International Conference on Learning Representations (ICLR). – 2023', 'Proceedings of ICLR 2023'),
                    (11, 'Advances in Neural Information Processing Systems 33. – 2020', 'Proceedings of NeurIPS 2020')):
    cut(FIRST_REFERENCE + n - 1, (old, new))
for n in (17, 23, 24, 25, 26, 27, 30, 31, 32, 46):
    web_page = P[FIRST_REFERENCE + n - 1]
    set_text(web_page, web_page.text.replace('. Հասանելի է՝ ', '. – '))
kept = sorted((n for n in range(1, REFERENCES + 1) if n not in DROPPED), key=lambda n: P[FIRST_REFERENCE + n - 1].text.casefold())
cut(142, ' Նմանատիպ արդյունք նկարագրված է նաև [36]-ում։')


def renumber(match):
    numbers = [str(x) for x in sorted(kept.index(int(n)) + 1 for n in match[2].split(',') if int(n) in kept)]
    return match[1] + '[' + ', '.join(numbers) + ']' if numbers else ''


for p in P[:FIRST_REFERENCE]:
    if p._p.getparent() is None:
        continue
    new = re.sub(r'( ?)\[(\d+(?:, ?\d+)*)\]', renumber, p.text)
    if new != p.text:
        set_text(p, new)
set_text(P[FIRST_REFERENCE + 30], P[FIRST_REFERENCE + 30].text + ' ; ' + P[FIRST_REFERENCE + 31].text)
anchor = P[FIRST_REFERENCE - 1]._p                 # the heading; put the references after it alphabetically
for n in reversed(kept):
    reference = P[FIRST_REFERENCE + n - 1]
    reference.paragraph_format.line_spacing = None    # inherit 1.5, 12 pt like the text
    for run in reference.runs:
        run.font.size = None
    anchor.addnext(reference._p)
drop(*(P[FIRST_REFERENCE + n - 1] for n in DROPPED))
# Title page: no line after the student's name
student = next(row.cells[1].paragraphs[0] for row in T[0].rows if row.cells[0].text.startswith('Ուսանող'))
for run in student.runs:
    run.text = run.text.replace('_', '').rstrip() if '_' in run.text else run.text
assert student.text.strip() == 'Ղազարյան Մարիամ', student.text
# Page 2: the university's assignment form instead of the old layout
ASSIGNMENT_FIRST, ASSIGNMENT_LAST = 19, 47
assert P[ASSIGNMENT_FIRST].text.startswith('ՀԱՅԱՍՏԱՆԻ ԱԶԳԱՅԻՆ') and P[ASSIGNMENT_LAST + 1].text == 'ԲՈՎԱՆԴԱԿՈՒԹՅՈՒՆ'
section_end = [p for p in P[ASSIGNMENT_FIRST:ASSIGNMENT_LAST + 1] if p._p.findall('.//' + qn('w:sectPr'))]  # unnumbered pages end here
assert len(section_end) <= 1
assignment_page.build(d, section_end[0] if section_end else P[ASSIGNMENT_LAST + 1])
drop(*(p for p in P[ASSIGNMENT_FIRST:ASSIGNMENT_LAST + 1] if p not in section_end))
d.save(DST)
print(DST)
