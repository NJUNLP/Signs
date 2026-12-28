"""Fixed R1 prompt and code extractor for the paired LiveCodeBench v6 protocol."""
from __future__ import annotations
import ast
import re
import textwrap
from typing import Any

ACE_CODE_INSTR_NOSTARTER = 'Write Python code to solve the problem. Please place the solution code in the following format:\n```python\n# Your solution code here\n```'

ACE_CODE_INSTR_HASSTARTER = 'Please place the solution code in the following format:\n```python\n# Your solution code here\n```'


def _ace_user_content_lcb(problem: Any) -> str:
    """Reproduce AceReason inference.py's preprocess_livecodebench prompt."""
    question = (problem.question_content or '').strip()
    starter = problem.starter_code or ''
    if starter:
        question += '\n\nSolve the problem starting with the provided function header.\n\nFunction header:\n```\n' + starter + '\n```\n\n' + ACE_CODE_INSTR_HASSTARTER
    else:
        question += '\n\n' + ACE_CODE_INSTR_NOSTARTER
    return question


def render_lcb_prompt(problem: Any) -> str:
    """Use the same fixed R1 shell for every teacher and student."""
    return "<｜User｜>" + _ace_user_content_lcb(problem) + "<｜Assistant｜><think>\n"

_ACE_CODE_FENCE_RE = re.compile('```[Pp]ython(?:[a-zA-Z0-9_]*)\\r?\\n(.*?)```', re.DOTALL)

_MAIN_GUARD_RE = re.compile('__name__\\s*==\\s*[\'"]__main__[\'"]')


def _ace_extract_top_level_segments(code_str: str) -> list[str]:
    tree = ast.parse(code_str)
    extracted: list[str] = []
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom, ast.Assign, ast.AnnAssign, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            segment = ast.get_source_segment(code_str, node)
            if segment is not None:
                extracted.append(segment)
    return extracted


def _ace_post_process_code(code: str) -> str:
    code = code.split('</code>')[0]
    code = code.replace('```python', '')
    code = code.split('```')[0]
    code = code.replace('<code>', '')
    code = code.replace('\t', '    ')
    code = _MAIN_GUARD_RE.sub('True', code)
    return code


def extract_acereason_code(response: str, starter_code: str) -> str:
    """Extract Python code after reasoning (declarations for call-based, last fence for stdio)."""
    if '</think>' in response:
        gradable = response.split('</think>', 1)[-1]
    else:
        gradable = response
    matches = _ACE_CODE_FENCE_RE.findall(gradable)
    if not matches:
        return ''
    matches = [textwrap.dedent(m) for m in matches]
    if starter_code:
        try:
            segments = _ace_extract_top_level_segments('\n'.join(matches))
        except SyntaxError:
            return ''
        if not segments:
            return ''
        generation = '\n'.join(segments)
    else:
        generation = matches[-1]
    return _ace_post_process_code(generation)
