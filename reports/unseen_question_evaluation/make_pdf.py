import markdown, re
from fpdf import FPDF
D = "reports/unseen_question_evaluation/"
md = open(D + "unseen_question_evaluation_report.md").read()
# Python-Markdown needs a blank line before a list; add it where the report has none
lines, fixed = md.split("\n"), []
for line in lines:
    is_item = bool(re.match(r"\s*(\d+\.|[-*]) ", line))
    if is_item and fixed and fixed[-1].strip() and not re.match(r"\s*(\d+\.|[-*]) ", fixed[-1]) and not fixed[-1].startswith("|"):
        fixed.append("")
    fixed.append(line)
html = markdown.markdown("\n".join(fixed), extensions=["tables"])
html = html.replace("<code>", "<i>").replace("</code>", "</i>")
def strip_cell(m):
    return m.group(1) + re.sub(r"</?(i|em|strong|b|code|a)[^>]*>", "", m.group(2)) + m.group(3)
html = re.sub(r"(<t[dh][^>]*>)(.*?)(</t[dh]>)", strip_cell, html, flags=re.S)
pdf = FPDF(orientation="L", format="A4"); pdf.set_auto_page_break(True, 12); pdf.set_margins(10, 10, 10)
F = "/usr/share/fonts/truetype/dejavu/"
pdf.add_font("DejaVu", "", F + "DejaVuSans.ttf"); pdf.add_font("DejaVu", "B", F + "DejaVuSans-Bold.ttf")
pdf.add_font("DejaVu", "I", F + "DejaVuSansMono-Oblique.ttf"); pdf.add_font("DejaVu", "BI", F + "DejaVuSansMono-BoldOblique.ttf")
pdf.set_font("DejaVu", size=7.5); pdf.add_page()
pdf.write_html(html, font_family="DejaVu", table_line_separators=True)
pdf.output(D + "unseen_question_evaluation_report.pdf"); print("pdf pages", pdf.page_no())
