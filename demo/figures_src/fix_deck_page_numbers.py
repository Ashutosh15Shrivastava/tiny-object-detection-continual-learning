import sys
from pptx import Presentation
from pptx.util import Emu, Inches
for src, dst in ((sys.argv[1], sys.argv[2]), (sys.argv[3], sys.argv[4])):
    prs = Presentation(src)
    n = 0
    for i, s in enumerate(prs.slides, 1):
        for sh in s.shapes:
            if sh.has_text_frame and sh.left > Emu(12 * 914400) and sh.top > Emu(int(6.7 * 914400)) and sh.text_frame.text.strip().isdigit():
                right = sh.left + sh.width
                sh.width = Inches(0.45); sh.left = right - Inches(0.45); n += 1
            if sh.has_text_frame and sh.text_frame.text == 'yes' and sh.left + sh.width > prs.slide_width:
                sh.width = Inches(0.5); n += 1
    prs.save(dst); print(dst, n)
