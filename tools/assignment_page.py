"""Page 2 of the coursework: the assignment form of the university (used by build_short25_docx.py)."""
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH as ALIGN
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt

WIDTH = 17.0  # cm between the margins
CAPTION = 9
TASKS = ['Աշխատանքի թեման․ Կեղծ լուրերի հայտնաբերման և ճշգրտման ավտոմատացված համակարգի մշակումը։',
         'Տվյալների նախնական մշակում (Data Preprocessing)։', 'Հատկանիշների դուրս բերում (Feature engineering)։',
         'Մոդելի իրականացում (Model Implementation)։', 'Ճշգրտության ստուգում և մոդելի գնահատում։', 'Եզրակացություններ։',
         'Կատարման ժամանակացույցը']
SCHEDULE = ['7.1 Առաջին ատեստավորում՝ 9-րդ շաբաթ', '7.2 Երկրորդ ատեստավորում՝ 15-րդ շաբաթ', '7.3 Կուրսային աշխատանքի պաշտպանություն']


def line_below(properties, tag, style='single', size=6):
    borders = OxmlElement(tag)
    bottom = OxmlElement('w:bottom')
    for key, value in (('val', style), ('sz', str(size)), ('space', '1'), ('color', '000000')):
        bottom.set(qn('w:' + key), value)
    borders.append(bottom)
    properties.append(borders)


def write(p, text, align=ALIGN.LEFT, size=None, bold=False, before=0, after=0, left=0.0, hanging=0.0):
    p.alignment = align
    f = p.paragraph_format
    f.line_spacing, f.space_before, f.space_after = 1.0, Pt(before), Pt(after)
    f.left_indent, f.first_line_indent = Cm(left), Cm(-hanging)
    run = p.add_run(text)
    run.bold, run.font.size = bold, Pt(size) if size else None
    return p


def build(document, before):
    """Insert the form in front of the paragraph `before`."""
    def paragraph(text, **kw):
        p = document.add_paragraph()
        before._p.addprevious(p._p)
        return write(p, text, **kw)

    def gap(points):
        paragraph('').paragraph_format.line_spacing = Pt(points)  # an exact height, whatever the font

    def row(cells, space=0):
        """cells: (width in cm, text, caption below, underlined)"""
        table = document.add_table(rows=2, cols=len(cells))
        table.alignment, table.autofit = WD_TABLE_ALIGNMENT.CENTER, False
        for column, (width, text, caption, underlined) in enumerate(cells):
            top, low = table.cell(0, column), table.cell(1, column)
            top.width = low.width = Cm(width)
            centred = underlined or caption
            write(top.paragraphs[0], text, align=ALIGN.CENTER if centred else ALIGN.LEFT, before=space)
            write(low.paragraphs[0], caption, align=ALIGN.CENTER, size=CAPTION, before=1)
            if underlined:
                line_below(top._tc.get_or_add_tcPr(), 'w:tcBorders')
        before._p.addprevious(table._tbl)
        gap(4)

    head = paragraph('ՀԱՅԱՍՏԱՆԻ ԱԶԳԱՅԻՆ ՊՈԼԻՏԵԽՆԻԿԱԿԱՆ ՀԱՄԱԼՍԱՐԱՆ', align=ALIGN.CENTER)
    head.paragraph_format.page_break_before = True
    line_below(paragraph('(ՀԻՄՆԱԴՐԱՄ)', align=ALIGN.CENTER, after=10)._p.get_or_add_pPr(), 'w:pBdr', 'double')
    row([(11.5, 'ՏՀՏԷ', '', True), (5.5, 'ինստիտուտ/ֆակուլտետ', '', False)])
    row([(11.5, 'ՏՏ և Ա', '(ամբիոնի անվանումը)', True), (5.5, 'ամբիոն', '', False)])
    row([(11.5, 'Արհեստական բանականությամբ համակարգեր', '(մասնագիտության անվանումը)', True), (5.5, 'մասնագիտություն', '', False)])
    row([(11.5, 'ՏՏ361', '', True), (5.5, 'ակադեմիական խումբ', '', False)])
    paragraph('ԿՈՒՐՍԱՅԻՆ ԱՇԽԱՏԱՆՔԻ ԱՌԱՋԱԴՐԱՆՔ', align=ALIGN.CENTER, bold=True, before=12, after=12)
    row([(11.0, 'ԲՆԱԿԱՆ ԼԵԶՎԻ ՄՇԱԿՈՒՄ', '(առարկայի անվանումը)', True)])
    row([(11.0, 'Ղազարյան Մարիամ', '(ուսանողի ազգանուն, անուն, հայրանուն)', True)])
    gap(12)
    for number, text in enumerate(TASKS, 1):
        paragraph(f'{number}.\t{text}', left=0.9, hanging=0.9, after=4)
    for text in SCHEDULE:
        paragraph(text, left=1.7, after=4)
    gap(10)
    for role, name in (('Աշխատանքի ղեկավար՝', 'Նիկողոսյան Կ. Հ.'), ('Ամբիոնի վարիչ՝', 'Մանուկյան Ս. Ա.')):
        row([(5.6, role, '', False), (4.6, '', '(ստորագրություն)', True), (0.3, '', '', False), (6.5, name, '(ազգանուն, անուն, հայրանուն)', False)], space=10)
    row([(2.4, 'Ուսանող՝', '', False), (WIDTH - 2.4, '', 'ամսաթիվ, ուսանողի ստորագրություն', True)], space=10)
