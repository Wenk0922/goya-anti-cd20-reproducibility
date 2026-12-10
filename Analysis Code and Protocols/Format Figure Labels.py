"""Typeset labels on the twelve Matplotlib PDF plates produced by the analysis.

Install PyMuPDF and pypdf, plus Pillow for optional TIFF export. The formatter
expects the vector PDFs exported by the original figure scripts. It rewrites
only selected native text objects, preserving the original fonts, geometry,
colors and scientific panel data. Final figure dimensions match each source.
"""
import re, shutil
from pathlib import Path
import fitz
from pypdf import PdfReader
from pypdf.generic import DecodedStreamObject, ContentStream
STATES={
'MaligB_DarkZone_Prolif':'Dark Zone cycling malignant B',
'Effector_NK_Myeloid':'NK and myeloid effectors',
'Monocytes_and_Macrophages':'Monocytes and macrophages',
'MaligB_NonProlif_CD58Zero':'Noncycling B, CD58 undet.',
'Total_MaligB':'Total malignant B',
'CD58Zero_Frac_of_B':'CD58-undetected B fraction',
'T_cells_CD4':'CD4 T cells', 'NK_cells':'NK cells',
'MaligB_NonProlif_CD58Pos':'Noncycling B, CD58 det.',
'T_cells_CD8':'CD8 T cells'}

def font_widths(f):
 widths={};els=f['/DescendantFonts'][0].get_object()['/W'];i=0
 while i<len(els):
  start=int(els[i]);item=els[i+1];i+=2
  if isinstance(item,list):
   for j,v in enumerate(item,start):widths[chr(j)]=float(v)/1000
  else:
   for j in range(start,int(item)+1):widths[chr(j)]=float(els[i])/1000
   i+=1
 return widths

def bval(s):return s.original_bytes if hasattr(s,'original_bytes') else bytes(s)
def chunks(text):
 # Each tuple represents a baseline, subscript or italic-letter run in the native text frame.
 if text.startswith('Locked Equal-Weight S_dual ='):text='Locked equal-weight S_dual = z(Axis 1 − z(CD58))'
 if text.startswith('GOYA ') and 'log2(HR_int)' in text:text=text.replace('log2(', 'log_2(')
 for key,name in STATES.items():text=text.replace(key,name)
 seq=[];pos=0
 for m in re.finditer(r'(S)_(dual)|(P)_(nonlin|int)|(HR)_(int)|(log)_(2)',text):
  if m.start()>pos:seq.append((text[pos:m.start()],'normal'))
  base,sub=m[0].split('_');seq.extend([(base,'italic' if base in ('P','S') else 'normal'),(sub,'sub')]);pos=m.end()
 if pos<len(text):seq.append((text[pos:],'normal'))
 assert not any('_' in s for s,k in seq),seq
 return seq

def fmt(x):return f'{x:.5f}'.rstrip('0').rstrip('.') or '0'
def make(f, key, output, tiff=False):
 name='Figure '+key;out=output/(name+'.pdf')
 if f.resolve()==out.resolve():raise ValueError('Choose an output directory separate from the source figures.')
 reader=PdfReader(f);doc=fitz.open(f);page=doc[0]; fonts=reader.pages[0]['/Resources']['/Font'].get_object(); glyphs={str(k):font_widths(v.get_object()) for k,v in fonts.items()}; logs=[]
 def transform(raw):
  txtblock=raw[0]
  if b'\x00_' not in txtblock:return txtblock
  mem=DecodedStreamObject();mem.set_data(txtblock);ops=ContentStream(mem,reader).operations
  assert [v for _,v in ops] in ([b'BT',b'Tf',b'Td',b'TJ',b'ET'],[b'BT',b'Tf',b'Td',b'Tj',b'ET']),[o for _,o in ops]
  assert list(ops[2][0])==[0,0]; font=str(ops[1][0][0]);size=float(ops[1][0][1]); vals=(ops[3][0][0] if ops[3][1]==b'TJ' else [ops[3][0][0]]);text=''.join(bval(v).decode('utf-16-be') for v in vals if isinstance(v,(str,bytes))); widths=glyphs[font]
  def measure(st):
   for ch in st:assert ch in widths,(ch,key,st)
   return sum(widths[ch] for ch in st)
  old=sum(measure(bval(v).decode('utf-16-be')) if isinstance(v,(str,bytes)) else -float(v)/1000 for v in vals)*size
  seq=chunks(text);advance=sum(measure(st)*size*(.74 if typ=='sub' else 1) for st,typ in seq)
  alignment=1 if key in ('S2','S4') or text=='S_dual' else (.0 if text.startswith('P_nonlin') else .5)
  x=(old-advance)*alignment;entries=['BT'];
  for st,typ in seq:
   fs=size*(.74 if typ=='sub' else 1);dy=-.21*size if typ=='sub' else 0;sh=.2 if typ=='italic' else 0
   entries.append(f'{font} {fmt(fs)} Tf\n1 0 {fmt(sh)} 1 {fmt(x)} {fmt(dy)} Tm\n<{st.encode("utf-16-be").hex()}> Tj');x+=measure(st)*fs
  entries.append('ET'); logs.append((text,' '.join(q for q,k in seq),old,advance));return '\n'.join(entries).encode('ascii')
 for xref in page.get_contents():
  data=doc.xref_stream(xref);new=re.sub(rb'(?m)^BT\r?\n.*?^ET(?=\r?$)', transform,data,flags=re.S);
  if data!=new:doc.update_stream(xref,new)
 if logs:doc.save(out,garbage=1,deflate=True);doc.close()
 else:doc.close();shutil.copyfile(f,out)
 with fitz.open(out) as d:
  page=d[0]
  assert '_' not in page.get_text(), f'Unexpected underscore in {name}'
  if tiff:
   pix=page.get_pixmap(dpi=600,colorspace=fitz.csRGB,alpha=False)
   pix.pil_save(str(out.with_suffix('.tif')),format='TIFF',compression='tiff_lzw',dpi=(600,600))
 print(f'{name}: {len(logs)} typeset labels')

def inventory(folder, prefix):
 files={}
 for path in sorted(folder.glob('*.pdf')):
  m=re.match(rf'^Figure[ _-]?({prefix}[1-6])(?=[ _.\-]|$)',path.name,re.IGNORECASE)
  if m:
   key=m.group(1).upper()
   if key in files:raise ValueError(f'Duplicate figure {key} in {folder}')
   files[key]=path
 expected={prefix+str(i) for i in range(1,7)}
 if set(files)!=expected:raise ValueError(f'Expected {sorted(expected)} in {folder}, found {sorted(files)}')
 return files

if __name__=='__main__':
 import argparse
 parser=argparse.ArgumentParser(description=__doc__)
 parser.add_argument('--main-input',required=True,type=Path)
 parser.add_argument('--supp-input',required=True,type=Path)
 parser.add_argument('--output',required=True,type=Path)
 parser.add_argument('--tiff',action='store_true',help='Also rasterize at 600 dpi to lossless RGB TIFF (LZW).')
 a=parser.parse_args();a.output.mkdir(parents=True,exist_ok=True)
 for path in (a.main_input,a.supp_input):
  if a.output.resolve()==path.resolve():raise ValueError('Output must be separate from the inputs.')
 plates=inventory(a.main_input,'')|inventory(a.supp_input,'S')
 for key,path in plates.items():make(path,key,a.output,a.tiff)
