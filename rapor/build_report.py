"""RAPOR.md dosyasından Word (.docx) ve PDF raporu üretir.

Gerekenler: pandoc (>= 2.19) ve LibreOffice (PDF + içindekiler güncellemesi için).
    python rapor/build_report.py

Akış:
  1. pandoc'un varsayılan referans belgesi alınır, stiller akademik rapora uyarlanır
     (Times New Roman 12 pt, iki yana yaslı metin, A4, 2,5 cm kenar boşluğu, sayfa numarası).
  2. RAPOR.md ön işlenir: kapak tablosu pandoc meta verisine çevrilir, sayfa sonları ve
     otomatik içindekiler eklenir.
  3. pandoc ile .docx üretilir (denklemler Word'ün yerel denklem biçimine dönüşür).
  4. LibreOffice ile içindekiler güncellenir ve PDF dışa aktarılır.
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "rapor"
NAME = "ids-focal-onnx-rapor"
FONT = "Times New Roman"

PAGEBREAK = '```{=openxml}\n<w:p><w:r><w:br w:type="page"/></w:r></w:p>\n```\n'
TOC = ('```{=openxml}\n'
       '<w:sdt><w:sdtPr><w:docPartObj><w:docPartGallery w:val="Table of Contents"/>'
       '<w:docPartUnique/></w:docPartObj></w:sdtPr><w:sdtContent>'
       '<w:p><w:pPr><w:pStyle w:val="TOCHeading"/></w:pPr><w:r><w:t>İçindekiler</w:t></w:r></w:p>'
       '<w:p><w:r><w:fldChar w:fldCharType="begin" w:dirty="true"/></w:r>'
       '<w:r><w:instrText xml:space="preserve"> TOC \\o "1-2" \\h \\z \\u </w:instrText></w:r>'
       '<w:r><w:fldChar w:fldCharType="separate"/></w:r>'
       '<w:r><w:t>(İçindekiler tablosunu güncellemek için sağ tıklayıp "Alanı Güncelleştir" seçin.)</w:t></w:r>'
       '<w:r><w:fldChar w:fldCharType="end"/></w:r></w:p>'
       '</w:sdtContent></w:sdt>\n```\n')

LUA = r'''
-- Tablo/şekil başlıklarını, ortalanmış şekilleri ve gevşek listeleri ayarlar.
local function starts(inl, prefix)
  local s = pandoc.utils.stringify(inl)
  return s:sub(1, #prefix) == prefix
end

function Para(el)
  if #el.content == 1 and el.content[1].t == "Image" then
    local img = el.content[1]
    img.attributes["width"] = "100%"
    return pandoc.Div({pandoc.Para({img})}, {["custom-style"] = "Figure Center"})
  end
  if #el.content >= 1 and el.content[1].t == "Emph" and starts(el.content[1], "Şekil") then
    return pandoc.Div({el}, {["custom-style"] = "Figure Caption"})
  end
  if #el.content >= 1 and el.content[1].t == "Strong" and starts(el.content[1], "Tablo") then
    return pandoc.Div({el}, {["custom-style"] = "Table Caption"})
  end
end

local function loosen(list)
  for i, item in ipairs(list.content) do
    for j, b in ipairs(item) do
      if b.t == "Plain" then item[j] = pandoc.Para(b.content) end
    end
  end
  return list
end
BulletList = loosen
OrderedList = loosen

-- Sütun genişlikleri içeriğin en uzun satırına göre; "±" etrafında satır bölünmesin.
local NBSP = "\u{00A0}"
local function cell_len(c)
  return utf8.len(pandoc.utils.stringify(c.contents)) or 1
end
function Table(t)
  t = t:walk({ Str = function(s)
    if s.text == "±" then return pandoc.Str(NBSP .. "±" .. NBSP) end end,
    Inlines = function(inl)
      local out = pandoc.Inlines{}
      for i, x in ipairs(inl) do
        local prev, nxt = inl[i-1], inl[i+1]
        local skip = x.t == "Space" and ((nxt and nxt.t == "Str" and nxt.text:find("±"))
                                       or (prev and prev.t == "Str" and prev.text:find("±")))
        if not skip then out:insert(x) end
      end
      return out
    end })
  local n = #t.colspecs
  local w = {}
  for i = 1, n do w[i] = 6 end
  local function scan(rows, cap)
    for _, row in ipairs(rows) do
      for i, c in ipairs(row.cells) do
        if i <= n then w[i] = math.max(w[i], math.min(cell_len(c) + 2, cap)) end
      end
    end
  end
  scan(t.head.rows, 12)  -- başlıklar satır kaydırabilir; genişliği gövde belirler
  for _, b in ipairs(t.bodies) do scan(b.body, 42) end
  local total = 0
  for i = 1, n do total = total + w[i] end
  for i, cs in ipairs(t.colspecs) do t.colspecs[i] = {cs[1], w[i] / total} end
  return t
end
'''

# --------------------------------------------------------------------------- #
# 1) Referans belge
# --------------------------------------------------------------------------- #
FONTS = (f'<w:rFonts w:ascii="{FONT}" w:hAnsi="{FONT}" w:eastAsia="{FONT}" w:cs="{FONT}"/>')

EXTRA_STYLES = f'''
<w:style w:type="paragraph" w:customStyle="1" w:styleId="FigureCenter">
  <w:name w:val="Figure Center"/><w:basedOn w:val="Normal"/><w:qFormat/>
  <w:pPr><w:keepNext/><w:spacing w:before="120" w:after="60"/><w:jc w:val="center"/></w:pPr>
</w:style>
<w:style w:type="paragraph" w:customStyle="1" w:styleId="FigureCaption">
  <w:name w:val="Figure Caption"/><w:basedOn w:val="Normal"/><w:qFormat/>
  <w:pPr><w:spacing w:before="0" w:after="240" w:line="264" w:lineRule="auto"/><w:jc w:val="both"/></w:pPr>
  <w:rPr><w:sz w:val="20"/><w:szCs w:val="20"/></w:rPr>
</w:style>
<w:style w:type="paragraph" w:customStyle="1" w:styleId="TableCaption">
  <w:name w:val="Table Caption"/><w:basedOn w:val="Normal"/><w:qFormat/>
  <w:pPr><w:keepNext/><w:spacing w:before="240" w:after="80"/></w:pPr>
  <w:rPr><w:sz w:val="22"/><w:szCs w:val="22"/></w:rPr>
</w:style>
<w:style w:type="paragraph" w:customStyle="1" w:styleId="Footer">
  <w:name w:val="footer"/><w:basedOn w:val="Normal"/>
  <w:pPr><w:jc w:val="center"/><w:spacing w:after="0"/></w:pPr>
  <w:rPr><w:sz w:val="20"/></w:rPr>
</w:style>
'''

FOOTER = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
          '<w:ftr xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
          '<w:p><w:pPr><w:pStyle w:val="Footer"/></w:pPr>'
          '<w:r><w:fldChar w:fldCharType="begin"/></w:r>'
          '<w:r><w:instrText xml:space="preserve"> PAGE </w:instrText></w:r>'
          '<w:r><w:fldChar w:fldCharType="separate"/></w:r><w:r><w:t>1</w:t></w:r>'
          '<w:r><w:fldChar w:fldCharType="end"/></w:r></w:p></w:ftr>')


def _set_style(xml: str, sid: str, ppr: str | None = None, rpr: str | None = None) -> str:
    m = re.search(r'(<w:style [^>]*w:styleId="%s".*?</w:style>)' % sid, xml, re.S)
    if not m:
        return xml
    st = m.group(1)
    if ppr is not None:
        st = re.sub(r"<w:pPr>.*?</w:pPr>|<w:pPr\s*/>", "", st, flags=re.S)
        st = st.replace("</w:style>", f"<w:pPr>{ppr}</w:pPr></w:style>")
    if rpr is not None:
        st = re.sub(r"<w:rPr>.*?</w:rPr>|<w:rPr\s*/>", "", st, flags=re.S)
        st = st.replace("</w:style>", f"<w:rPr>{rpr}</w:rPr></w:style>")
    return xml.replace(m.group(1), st)


def build_reference(tmp: Path) -> Path:
    ref = tmp / "ref.docx"
    with open(ref, "wb") as f:
        f.write(subprocess.run(["pandoc", "--print-default-data-file", "reference.docx"],
                               check=True, capture_output=True).stdout)
    src = tmp / "ref"
    with zipfile.ZipFile(ref) as z:
        z.extractall(src)

    s = (src / "word/styles.xml").read_text(encoding="utf-8")
    s = re.sub(r"<w:rFonts [^>]*/>", FONTS, s)
    s = s.replace('w:val="en-US" w:eastAsia="en-US"', 'w:val="tr-TR" w:eastAsia="tr-TR"')
    body = '<w:spacing w:before="0" w:after="140" w:line="312" w:lineRule="auto"/><w:jc w:val="both"/>'
    s = _set_style(s, "BodyText", ppr=body)
    s = _set_style(s, "Compact", ppr='<w:spacing w:before="20" w:after="20" w:line="240" w:lineRule="auto"/>',
                   rpr=FONTS + '<w:sz w:val="19"/><w:szCs w:val="19"/>')
    dark = '<w:color w:val="1A1A1A"/>'
    s = _set_style(s, "Title", ppr='<w:keepNext/><w:spacing w:before="2600" w:after="360"/><w:jc w:val="center"/>',
                   rpr=FONTS + '<w:b/><w:bCs/>' + dark + '<w:sz w:val="40"/><w:szCs w:val="40"/>')
    s = _set_style(s, "Subtitle", ppr='<w:keepNext/><w:spacing w:before="120" w:after="1600"/><w:jc w:val="center"/>',
                   rpr=FONTS + '<w:color w:val="404040"/><w:sz w:val="28"/><w:szCs w:val="28"/>')
    s = _set_style(s, "Author", ppr='<w:keepNext/><w:spacing w:before="60" w:after="60"/><w:jc w:val="center"/>',
                   rpr=FONTS + '<w:sz w:val="24"/>')
    s = _set_style(s, "Date", ppr='<w:spacing w:before="600" w:after="0"/><w:jc w:val="center"/>',
                   rpr=FONTS + '<w:sz w:val="24"/>')
    for sid, size, before, lvl in [("Heading1", 30, 360, 0), ("Heading2", 25, 240, 1), ("Heading3", 23, 200, 2)]:
        s = _set_style(s, sid,
                       ppr=f'<w:keepNext/><w:keepLines/><w:spacing w:before="{before}" w:after="120"/>'
                           f'<w:outlineLvl w:val="{lvl}"/>',
                       rpr=FONTS + '<w:b/><w:bCs/>' + dark + f'<w:sz w:val="{size}"/><w:szCs w:val="{size}"/>')
    s = _set_style(s, "TOCHeading", ppr='<w:keepNext/><w:spacing w:before="0" w:after="240"/><w:outlineLvl w:val="9"/>',
                   rpr=FONTS + '<w:b/><w:bCs/>' + dark + '<w:sz w:val="30"/><w:szCs w:val="30"/>')
    # Tablo: ince gri ızgara + başlık satırı gölgesi.
    borders = "".join(f'<w:{b} w:val="single" w:sz="4" w:space="0" w:color="A6A6A6"/>'
                      for b in ["top", "left", "bottom", "right", "insideH", "insideV"])
    s = re.sub(r'(<w:style w:type="table" w:default="1" w:styleId="Table">.*?<w:tblPr>)',
               r'\1<w:tblBorders>' + borders + '</w:tblBorders>', s, count=1, flags=re.S)
    s = re.sub(r'(<w:tblStylePr w:type="firstRow">)',
               r'\1<w:tcPr><w:shd w:val="clear" w:color="auto" w:fill="EDEDED"/></w:tcPr>', s, count=1)
    s = s.replace("</w:styles>", EXTRA_STYLES + "</w:styles>")
    (src / "word/styles.xml").write_text(s, encoding="utf-8")

    # A4, 2,5 cm kenar boşlukları, altbilgide sayfa numarası.
    (src / "word/footer1.xml").write_text(FOOTER, encoding="utf-8")
    rels = (src / "word/_rels/document.xml.rels").read_text(encoding="utf-8")
    rels = rels.replace("</Relationships>",
                        '<Relationship Id="rIdFtr1" Type="http://schemas.openxmlformats.org/'
                        'officeDocument/2006/relationships/footer" Target="footer1.xml"/></Relationships>')
    (src / "word/_rels/document.xml.rels").write_text(rels, encoding="utf-8")
    ct = (src / "[Content_Types].xml").read_text(encoding="utf-8")
    ct = ct.replace("</Types>", '<Override PartName="/word/footer1.xml" ContentType="application/'
                    'vnd.openxmlformats-officedocument.wordprocessingml.footer+xml"/></Types>')
    (src / "[Content_Types].xml").write_text(ct, encoding="utf-8")
    d = (src / "word/document.xml").read_text(encoding="utf-8")
    sect = ('<w:sectPr><w:footerReference w:type="default" r:id="rIdFtr1"/>'
            '<w:pgSz w:w="11906" w:h="16838"/>'
            '<w:pgMar w:top="1418" w:right="1418" w:bottom="1418" w:left="1418" '
            'w:header="709" w:footer="709" w:gutter="0"/><w:titlePg/></w:sectPr>')
    d = re.sub(r"<w:sectPr.*?</w:sectPr>|<w:sectPr\s*/>", sect, d, flags=re.S)
    if 'xmlns:r=' not in d:
        d = d.replace("<w:document ", '<w:document xmlns:r="http://schemas.openxmlformats.org/'
                      'officeDocument/2006/relationships" ', 1)
    (src / "word/document.xml").write_text(d, encoding="utf-8")

    out = tmp / "reference.docx"
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(src.rglob("*")):
            if p.is_file():
                z.write(p, p.relative_to(src).as_posix())
    return out


# --------------------------------------------------------------------------- #
# 2) Markdown ön işleme
# --------------------------------------------------------------------------- #
def preprocess(md: str) -> str:
    cover = re.search(r"<!-- cover-start -->(.*?)<!-- cover-end -->", md, re.S).group(1)
    title = re.search(r"^# (.+)$", cover, re.M).group(1).strip()
    subtitle = re.search(r"^\*\*(.+)\*\*$", cover, re.M).group(1).strip()
    fields = dict(re.findall(r"^\| \*\*(.+?)\*\* \| (.+?) \|$", cover, re.M))
    authors = [fields["Hazırlayan"], fields["Bölüm"],
               f"Ders: {fields['Ders']}", f"Öğretim Üyesi: {fields['Öğretim Üyesi']}",
               fields["Kaynak kod"]]
    q = lambda s: '"' + s.replace('"', '\\"') + '"'  # noqa: E731
    yaml = ("---\n"
            f"title: {q(title)}\nsubtitle: {q(subtitle)}\n"
            "author:\n" + "".join(f"  - {q(a)}\n" for a in authors) +
            f"date: {q(fields['Tarih'])}\nlang: tr-TR\n---\n\n")
    body = md.replace(md[md.index("<!-- cover-start -->"):md.index("<!-- cover-end -->")
                         + len("<!-- cover-end -->")], "")
    # Kapak → sayfa sonu → Özet/Abstract → sayfa sonu → İçindekiler → sayfa sonu → Giriş
    body = PAGEBREAK + body.lstrip()
    body = body.replace("<!-- pagebreak -->", PAGEBREAK + "\n" + TOC + "\n" + PAGEBREAK, 1)
    body = body.replace("<!-- pagebreak -->", PAGEBREAK)
    # Kaynaklar ve Ek yeni sayfadan başlasın.
    for h in ["## Kaynaklar", "## Ek A."]:
        body = body.replace("\n" + h, "\n" + PAGEBREAK + "\n" + h)
    return yaml + body


def enable_update_fields(docx: Path) -> None:
    """Word belgeyi açarken içindekiler alanını güncellemeyi önersin."""
    tmp = docx.with_suffix(".tmp")
    with zipfile.ZipFile(docx) as zin, zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zout:
        for item in zin.infolist():
            data = zin.read(item.filename)
            if item.filename == "word/settings.xml":
                s = data.decode("utf-8")
                if "updateFields" not in s:
                    s = re.sub(r"(<w:settings[^>]*>)", r'\1<w:updateFields w:val="true"/>', s, count=1)
                data = s.encode("utf-8")
            if not item.filename.endswith("/"):
                zout.writestr(item, data)
    tmp.replace(docx)


# --------------------------------------------------------------------------- #
# 3) LibreOffice: içindekileri güncelle + PDF
# --------------------------------------------------------------------------- #
UNO_SCRIPT = r'''
import sys, time, uno
from com.sun.star.beans import PropertyValue
def prop(n, v):
    p = PropertyValue(); p.Name = n; p.Value = v; return p
src, pdf, port = sys.argv[1], sys.argv[2], sys.argv[3]
local = uno.getComponentContext()
resolver = local.ServiceManager.createInstanceWithContext("com.sun.star.bridge.UnoUrlResolver", local)
for _ in range(60):
    try:
        ctx = resolver.resolve(f"uno:socket,host=localhost,port={port};urp;StarOffice.ComponentContext"); break
    except Exception:
        time.sleep(0.5)
desktop = ctx.ServiceManager.createInstanceWithContext("com.sun.star.frame.Desktop", ctx)
doc = desktop.loadComponentFromURL(uno.systemPathToFileUrl(src), "_blank", 0, (prop("Hidden", True),))
for _ in range(2):  # iki tur: sayfa numaraları içindekiler eklendikten sonra kesinleşir
    idx = doc.getDocumentIndexes()
    for i in range(idx.getCount()):
        idx.getByIndex(i).update()
    doc.getTextFields().refresh()
doc.storeToURL(uno.systemPathToFileUrl(pdf), (prop("FilterName", "writer_pdf_Export"),))
doc.close(True)
try:
    desktop.terminate()
except Exception:
    pass
'''


def to_pdf(docx: Path, pdf: Path) -> None:
    port = "2083"
    profile = tempfile.mkdtemp(prefix="lo_profile_")
    soffice = shutil.which("soffice") or shutil.which("libreoffice")
    proc = subprocess.Popen([soffice, "--headless", "--invisible", "--norestore",
                             f"-env:UserInstallation=file://{profile}",
                             f"--accept=socket,host=localhost,port={port};urp;"],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        script = Path(profile) / "uno_pdf.py"
        script.write_text(UNO_SCRIPT, encoding="utf-8")
        subprocess.run([sys.executable, str(script), str(docx), str(pdf), port], check=True)
    finally:
        time.sleep(1)
        proc.kill()
        shutil.rmtree(profile, ignore_errors=True)


def main() -> None:
    OUT.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        ref = build_reference(tmp)
        md = tmp / "rapor.md"
        md.write_text(preprocess((ROOT / "RAPOR.md").read_text(encoding="utf-8")), encoding="utf-8")
        lua = tmp / "filter.lua"
        lua.write_text(LUA, encoding="utf-8")
        docx = OUT / f"{NAME}.docx"
        subprocess.run(["pandoc", str(md), "-f", "markdown+pipe_tables+tex_math_dollars",
                        "-o", str(docx), "--reference-doc", str(ref), "--lua-filter", str(lua),
                        "--shift-heading-level-by=-1", f"--resource-path={ROOT}"],
                       check=True, cwd=ROOT)
        enable_update_fields(docx)
        to_pdf(docx, OUT / f"{NAME}.pdf")
    print("Üretildi:", docx.relative_to(ROOT), "ve", (OUT / f"{NAME}.pdf").relative_to(ROOT))


if __name__ == "__main__":
    os.chdir(ROOT)
    main()
