import os
import subprocess
import re
import shutil
from datetime import datetime
from .config import OUTPUTS_DIR

# ===== 1. FONCTIONS D'ÉCHAPPEMENT LATEX =====

def escape_text_for_latex(text: str) -> str:
    """
    Échappe le texte brut pour LaTeX, mais PRESERVE les formules mathématiques
    entourées de symboles dollar ($...$).
    """
    if not isinstance(text, str):
        return ""
    
    # Découper le texte : les parties impaires seront les formules $...$
    parts = re.split(r'(\$.*?\$)', text)
    result = []
    
    for i, part in enumerate(parts):
        if i % 2 == 1:
            # Formule mathématique : on ne l'échappe pas
            result.append(part.replace('\\\\', '\\'))
        else:
            # Texte normal : on échappe les caractères spéciaux
            p = part.replace('\\', r'\textbackslash{}')
            p = p.replace('&',  r'\&')
            p = p.replace('%',  r'\%')
            p = p.replace('#',  r'\#')
            p = p.replace('_',  r'\_')
            p = p.replace('~',  r'\textasciitilde{}')
            result.append(p)
            
    return "".join(result)


def sanitize_plain_text(text: str) -> str:
    """
    Échappe agressivement tous les caractères spéciaux pour le texte OCR brut.
    """
    if not isinstance(text, str):
        return ""
    replacements = [
        ('\\', r'\textbackslash{}'),
        ('&',  r'\&'),
        ('%',  r'\%'),
        ('$',  r'\$'),
        ('#',  r'\#'),
        ('_',  r'\_'),
        ('{',  r'\{'),
        ('}',  r'\}'),
        ('~',  r'\textasciitilde{}'),
        ('^',  r'\textasciicircum{}'),
    ]
    for char, repl in replacements:
        text = text.replace(char, repl)
    return text


def clean_ollama_for_latex(text: str) -> str:
    """
    Convertit le Markdown simple d'Ollama en syntaxe LaTeX.
    """
    if not isinstance(text, str):
        return ""

    lines = text.strip().split('\n')
    output_lines = []
    in_itemize = False

    for line in lines:
        stripped = line.strip()
        if re.match(r'^[\*\-]\s+', stripped):
            if not in_itemize:
                output_lines.append(r'\begin{itemize}')
                in_itemize = True
            content = re.sub(r'^[\*\-]\s+', '', stripped)
            content = escape_text_for_latex(content)
            content = re.sub(r'\*\*(.*?)\*\*', r'\\textbf{\1}', content)
            output_lines.append(f'  \\item {content}')
        else:
            if in_itemize:
                output_lines.append(r'\end{itemize}')
                in_itemize = False
            if stripped:
                if stripped.startswith('## ') or stripped.startswith('# '):
                    title = escape_text_for_latex(stripped.lstrip('# '))
                    output_lines.append(f'\\subsection*{{{title}}}')
                else:
                    content = escape_text_for_latex(stripped)
                    content = re.sub(r'\*\*(.*?)\*\*', r'\\textbf{\1}', content)
                    output_lines.append(content)
            else:
                output_lines.append('')

    if in_itemize:
        output_lines.append(r'\end{itemize}')

    return '\n'.join(output_lines)

# ===== 2. GÉNÉRATION DU CONTENU LATEX =====

def build_latex(data: dict) -> str:
    source   = data.get("source", "API Microservice")
    date_str = datetime.now().strftime("%d/%m/%Y")

    local_data = data.get("local", {})
    groq_data  = data.get("groq_vision", {})

    matiere_raw      = groq_data.get("matiere", local_data.get("matiere", "Cours"))
    titre_seance_raw = groq_data.get("titre_seance", "Séance")
    niveau_raw       = groq_data.get("niveau", "N/A")

    matiere      = escape_text_for_latex(matiere_raw)
    titre_seance = escape_text_for_latex(titre_seance_raw)
    niveau       = escape_text_for_latex(niveau_raw)

    ollama_block = ""
    resume_ollama = local_data.get("resume", "")
    if resume_ollama:
        cleaned_resume = clean_ollama_for_latex(resume_ollama)
        ollama_block = (
            "\\begin{ollamabox}{Résumé Local (Ollama)}\n"
            f"{cleaned_resume}\n"
            "\\end{ollamabox}\n\\vspace{0.5cm}\n"
        )

    groq_block = ""
    if groq_data:
        concepts     = groq_data.get("concepts",      [])
        equations    = groq_data.get("equations_cles", [])
        explications = groq_data.get("explications",   [])

        groq_block = "\\section*{\\textcolor{groqpurple}{Analyse Experte (Groq Vision)}}\n"
        if concepts:
            # Reconstruct a markdown list to leverage clean_ollama_for_latex
            md_concepts = "\n".join(f"- {c}" if not (c.startswith("-") or c.startswith("*")) else c for c in concepts)
            latex_concepts = clean_ollama_for_latex(md_concepts)
            groq_block += (
                "\\begin{conceptbox}{Concepts clés}\n"
                f"{latex_concepts}\n"
                "\\end{conceptbox}\n\\vspace{0.5cm}\n"
            )

        if equations:
            eq_items = []
            for eq in equations:
                clean_eq = eq.replace('\\\\', '\\')
                eq_items.append(f"  \\item $\\displaystyle {clean_eq}$")
            eqs = "\n".join(eq_items)
            groq_block += (
                "\\begin{formulabox}{Formules détectées}\n"
                "\\begin{itemize}\n"
                f"{eqs}\n"
                "\\end{itemize}\n"
                "\\end{formulabox}\n\\vspace{0.5cm}\n"
            )

        if explications:
            groq_block += "\\subsection*{\\textcolor{explgreen}{Explications approfondies}}\n"
            for item in explications:
                name_raw = str(item.get("concept", ""))
                # On nettoie le nom en ligne simple (sans listes)
                name = re.sub(r'\*\*(.*?)\*\*', r'\\textbf{\1}', escape_text_for_latex(name_raw))
                
                expl_raw = str(item.get("explication", ""))
                expl = clean_ollama_for_latex(expl_raw)
                
                groq_block += (
                    f"\\begin{{explbox}}{{{name}}}\n{expl}\n\\end{{explbox}}\n"
                    "\\vspace{0.3cm}\n"
                )

        schemas = groq_data.get("schemas", [])
        if schemas:
            groq_block += "\\section*{\\textcolor{groqpurple}{Schémas et Illustrations}}\n"
            for schema in schemas:
                code = schema.get("code_tikz", "")
                breakdown_raw = schema.get("breakdown", "")
                
                if code:
                    # Nettoyage basique du code TikZ
                    code = code.replace('\\\\', '\\')
                    if "tikzpicture" not in code:
                        code = f"\\begin{{tikzpicture}}\n{code}\n\\end{{tikzpicture}}"
                    
                    breakdown = clean_ollama_for_latex(breakdown_raw)
                    
                    groq_block += (
                        "\\begin{schemabox}{Visualisation}\n"
                        "\\centering\n"
                        f"{code}\n"
                        "\\tcblower\n"
                        f"\\textbf{{Analyse du schéma :}}\n\n{breakdown}\n"
                        "\\end{schemabox}\n\\vspace{0.5cm}\n"
                    )

    texte_brut = sanitize_plain_text(data.get("texte_brut", ""))
    texte_section = ""
    if texte_brut:
        texte_section = (
            "\\section{Transcription brute (EasyOCR)}\n"
            "\\begin{tcolorbox}[colback=gray!5, colframe=gray!50, title=Texte OCR]\n"
            "{\\ttfamily\\small\n"
            f"{texte_brut}\n"
            "}\n"
            "\\end{tcolorbox}\n"
        )

    preamble = r"""\documentclass[12pt,a4paper]{article}
\usepackage[utf8]{inputenc}
\usepackage[T1]{fontenc}
\usepackage[french]{babel}
\usepackage{amsmath, amssymb, amsfonts}
\usepackage[margin=2.5cm]{geometry}
\usepackage{parskip}
\usepackage{enumitem}
\usepackage{fancyhdr}
\usepackage{xcolor}
\usepackage[most]{tcolorbox}
\usepackage{tikz}
\usetikzlibrary{shapes.geometric, arrows.meta, positioning, fit, backgrounds, calc}

% ===== Palette ADHD-Friendly =====
\definecolor{conceptblue}{RGB}{41, 98, 255}
\definecolor{formulaorange}{RGB}{255, 145, 0}
\definecolor{explgreen}{RGB}{0, 168, 107}
\definecolor{groqpurple}{RGB}{124, 58, 237}
\definecolor{ollamagreen}{RGB}{34, 139, 34}
\definecolor{titlebg}{RGB}{30, 30, 46}

% ===== Boîtes colorées =====
\newtcolorbox{conceptbox}[1]{%
  colback=conceptblue!8, colframe=conceptblue, coltitle=white,
  title={\large\bfseries #1},
  fonttitle=\bfseries, arc=4mm, enhanced,
  top=3mm, bottom=3mm,
  boxrule=1.5pt
}

\newtcolorbox{formulabox}[1]{%
  colback=formulaorange!8, colframe=formulaorange, coltitle=white,
  title={\large\bfseries #1},
  fonttitle=\bfseries, arc=2mm, enhanced,
  top=3mm, bottom=3mm,
  boxrule=1.5pt
}

\newtcolorbox{explbox}[1]{%
  colback=explgreen!6, colframe=explgreen, coltitle=white,
  title={\bfseries #1},
  fonttitle=\bfseries, arc=1mm, enhanced,
  boxrule=1pt
}

\newtcolorbox{ollamabox}[1]{%
  colback=ollamagreen!6, colframe=ollamagreen, coltitle=white,
  title={\large\bfseries #1},
  fonttitle=\bfseries, arc=3mm, enhanced,
  top=3mm, bottom=3mm,
  boxrule=1.5pt
}

\newtcolorbox{schemabox}[1]{%
  colback=white, colframe=groqpurple, coltitle=white,
  title={\large\bfseries #1},
  fonttitle=\bfseries, arc=2mm, enhanced,
  attach boxed title to top left={xshift=3mm, yshift=-3mm, yshifttext=-1mm},
  boxed title style={colback=groqpurple, arc=1mm},
  boxrule=1pt
}

% ===== En-tête / Pied de page =====
\pagestyle{fancy}
\fancyhf{}
"""
    header = (
        f"\\rhead{{\\textcolor{{groqpurple}}{{{matiere}}}}}\n"
        f"\\lhead{{\\textcolor{{conceptblue}}{{Note ADHD-Friendly}}}}\n"
        "\\cfoot{\\thepage}\n"
    )

    title_page = (
        "\\begin{document}\n"
        "\\begin{titlepage}\n"
        "\\centering\n"
        "\\vspace*{2cm}\n"
        "\\begin{tcolorbox}[colback=titlebg, colframe=titlebg, arc=10mm, sharp corners=southwest, boxrule=0pt, left=1cm, right=1cm, top=1cm, bottom=1cm]\n"
        "\\centering\n"
        f"{{\\Huge\\bfseries\\textcolor{{white}}{{{titre_seance}}} \\par}}\n"
        "\\end{tcolorbox}\n"
        "\\vspace{1.5cm}\n"
        f"{{\\Large\\bfseries Matière : \\textcolor{{conceptblue}}{{{matiere}}} \\par}}\n"
        "\\vspace{1cm}\n"
        "{\\large\\textbf{Compte-rendu de cours intelligent}\\par}\n"
        "\\vspace{0.8cm}\n"
        "\\begin{tabular}{rl}\n"
        f"\\textbf{{Niveau :}} & {niveau} \\\\\n"
        f"\\textbf{{Date :}}   & {date_str} \\\\\n"
        f"\\textbf{{Source :}} & \\textit{{{source}}} \\\\\n"
        "\\textbf{Auteurs :} & Omar Tarrouzi \\& Rayane Loukhmi \\\\\n"
        "\\end{tabular}\n"
        "\\vspace*{\\fill}\n"
        "{\\itshape Généré automatiquement par le pipeline SmartNotes\\par}\n"
        "\\end{titlepage}\n"
    )

    content = ollama_block + groq_block + texte_section
    footer = "\\end{document}\n"

    return preamble + header + title_page + content + footer

# ===== 3. COMPILATION PDF =====

def compile_latex_to_pdf(tex_path: str) -> str | None:
    """Compile le fichier .tex en .pdf en utilisant pdflatex."""
    pdflatex_path = shutil.which("pdflatex")
    if not pdflatex_path:
        fallback = os.path.expandvars(r"%LOCALAPPDATA%\Programs\MiKTeX\miktex\bin\x64\pdflatex.exe")
        if os.path.exists(fallback):
            pdflatex_path = fallback
            
    if not pdflatex_path:
        return None

    try:
        output_dir = os.path.dirname(os.path.abspath(tex_path))
        # Deux passes pour les références
        for i in range(2):
            subprocess.run(
                [pdflatex_path, "-interaction=nonstopmode",
                 f"-output-directory={output_dir}", os.path.abspath(tex_path)],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=60,
                cwd=output_dir
            )
        pdf_path = tex_path.replace(".tex", ".pdf")
        return pdf_path if os.path.exists(pdf_path) else None
    except:
        return None

def generate_full_pdf(data: dict, output_filename: str) -> str | None:
    """Orchestre la création du .tex et sa compilation en .pdf."""
    os.makedirs(OUTPUTS_DIR, exist_ok=True)
    tex_path = os.path.join(OUTPUTS_DIR, f"{output_filename}.tex")
    
    with open(tex_path, "w", encoding="utf-8") as f:
        f.write(build_latex(data))
    
    return compile_latex_to_pdf(tex_path)