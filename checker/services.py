import ast
import hashlib
import itertools
import io
import math
import os
import re
import sys
import zipfile
from collections import Counter, defaultdict
from difflib import SequenceMatcher

import jieba
from django.utils.html import escape
from pypdf import PdfReader
from pygments import lex
from pygments.lexers import get_lexer_for_filename
from pygments.token import Comment, Keyword, Literal, Name, Operator, Punctuation, Text
from sklearn.feature_extraction.text import TfidfVectorizer
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.cidfonts import UnicodeCIDFont
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer


TEXT_EXTENSIONS = {'.txt', '.docx', '.md'}
CODE_EXTENSIONS = {'.py', '.java', '.c', '.cpp', '.cc', '.js', '.ts'}
STOP_WORDS = {'的', '了', '和', '是', '在', '就', '都', '而', '及', '与', '着', '或', '一个', '我们'}
SEMANTIC_BACKEND_NONE = {'enabled': False, 'backend': 'disabled', 'model_name': '', 'message': '深度语义编码未启用。'}

_SEMANTIC_MODEL = None
_SEMANTIC_STATUS = None


def detect_submission_type(filename, expected_type='auto'):
    if expected_type in ('text', 'code'):
        return expected_type
    lower = filename.lower()
    for ext in CODE_EXTENSIONS:
        if lower.endswith(ext):
            return 'code'
    for ext in TEXT_EXTENSIONS.union({'.pdf'}):
        if lower.endswith(ext):
            return 'text'
    return 'unknown'


def parse_uploaded_file(uploaded_file, detected_type):
    name = uploaded_file.name.lower()
    raw_text = ''
    note = ''
    status = 'parsed'

    if name.endswith(('.txt', '.md')):
        uploaded_file.seek(0)
        raw_text = uploaded_file.read().decode('utf-8', errors='ignore')
    elif name.endswith('.docx'):
        raw_text = extract_docx_text(uploaded_file)
    elif name.endswith('.pdf'):
        try:
            raw_text = extract_pdf_text(uploaded_file)
            if not raw_text.strip():
                status = 'partial'
                note = 'PDF 已解析，但未提取到足够文本，可能是扫描版或图片版文档。'
        except Exception:
            status = 'failed'
            note = 'PDF 解析失败，请检查文件内容是否为可复制文本。'
    else:
        uploaded_file.seek(0)
        raw_text = uploaded_file.read().decode('utf-8', errors='ignore')

    raw_text = raw_text.strip()
    normalized = normalize_code(raw_text, uploaded_file.name) if detected_type == 'code' else normalize_text(raw_text)
    words = len([item for item in re.split(r'\s+', raw_text) if item.strip()])
    tokens = len(normalized.split()) if normalized else 0
    simhash_value = compute_simhash(normalized)

    if not raw_text:
        status = 'failed'
        note = note or '未提取到有效内容。'

    return {
        'raw_text': raw_text,
        'normalized': normalized,
        'note': note,
        'status': status,
        'word_count': words,
        'token_count': tokens,
        'simhash': simhash_value,
    }


def extract_docx_text(uploaded_file):
    uploaded_file.seek(0)
    with zipfile.ZipFile(uploaded_file) as archive:
        xml_bytes = archive.read('word/document.xml')
    xml_text = xml_bytes.decode('utf-8', errors='ignore')
    plain_text = re.sub(r'<[^>]+>', '\n', xml_text)
    return re.sub(r'\n+', '\n', plain_text)


def extract_pdf_text(uploaded_file):
    uploaded_file.seek(0)
    reader = PdfReader(uploaded_file)
    return '\n'.join(page.extract_text() or '' for page in reader.pages)


def normalize_text(text):
    tokens = [token.strip() for token in jieba.cut(text or '') if token.strip()]
    filtered = [token for token in tokens if token not in STOP_WORDS]
    return ' '.join(filtered)


def normalize_code(code_text, filename):
    try:
        lexer = get_lexer_for_filename(filename, stripall=True)
        token_stream = lex(code_text, lexer)
    except Exception:
        token_stream = []

    normalized_tokens = []
    for token_type, token_value in token_stream:
        value = token_value.strip()
        if not value or token_type in Text or token_type in Comment:
            continue
        if token_type in Name:
            normalized_tokens.append('IDENT')
        elif token_type in Literal.Number:
            normalized_tokens.append('NUMBER')
        elif token_type in Literal.String:
            normalized_tokens.append('STRING')
        elif token_type in Keyword:
            normalized_tokens.append(value.upper())
        elif token_type in Operator or token_type in Punctuation:
            normalized_tokens.append(value)
        else:
            normalized_tokens.append(value)

    if not normalized_tokens:
        fallback = re.findall(r'[A-Za-z_]+|\d+|==|!=|<=|>=|[{}()\[\];,=+\-*/<>]', code_text)
        normalized_tokens = ['IDENT' if token.isidentifier() else token for token in fallback]
    return ' '.join(normalized_tokens)


def compute_simhash(normalized_text):
    tokens = normalized_text.split()
    if not tokens:
        return ''
    weights = Counter(tokens)
    vector = [0] * 64
    for token, weight in weights.items():
        digest = hashlib.md5(token.encode('utf-8')).hexdigest()
        binary = bin(int(digest[:16], 16))[2:].zfill(64)
        for index, bit in enumerate(binary):
            vector[index] += weight if bit == '1' else -weight
    return ''.join('1' if value >= 0 else '0' for value in vector)


def simhash_similarity(hash_a, hash_b):
    if not hash_a or not hash_b:
        return 0.0
    distance = sum(1 for left, right in zip(hash_a, hash_b) if left != right)
    return 1.0 - distance / float(len(hash_a))


def compute_tfidf_similarity(left_text, right_text):
    if not left_text.strip() or not right_text.strip():
        return 0.0
    vectorizer = TfidfVectorizer(token_pattern=r'(?u)\b\w+\b')
    matrix = vectorizer.fit_transform([left_text, right_text])
    return float((matrix[0] * matrix[1].T).A[0][0])


def semantic_model_enabled():
    return not any(arg == 'test' for arg in sys.argv)


def _semantic_status(enabled, backend, model_name, message, detail=''):
    return {
        'enabled': enabled,
        'backend': backend,
        'model_name': model_name,
        'message': message,
        'detail': detail,
    }


def _vector_dot(left_vec, right_vec):
    try:
        return float((left_vec * right_vec).sum())
    except Exception:
        pass
    return sum(float(left) * float(right) for left, right in zip(left_vec, right_vec))


def _vector_norm(vector):
    try:
        return math.sqrt(float((vector * vector).sum()))
    except Exception:
        pass
    return math.sqrt(sum(float(item) * float(item) for item in vector))


def _teacher_semantic_enabled(teacher):
    if teacher is None:
        return True
    config = get_scoring_config(teacher)
    return bool(config.semantic_enabled) if config else True


def get_semantic_model(teacher=None):
    global _SEMANTIC_MODEL, _SEMANTIC_STATUS
    if not _teacher_semantic_enabled(teacher):
        base = _SEMANTIC_STATUS or _semantic_status(False, 'disabled', os.environ.get('SEMANTIC_ST_MODEL_NAME', 'paraphrase-multilingual-MiniLM-L12-v2'), '深度语义增强当前已关闭。')
        _SEMANTIC_STATUS = _semantic_status(False, base.get('backend', 'disabled'), base.get('model_name', ''), '深度语义增强当前已关闭。', '教师已在评分策略中关闭深度语义增强。')
        return None
    if not semantic_model_enabled():
        _SEMANTIC_STATUS = _semantic_status(False, 'disabled', '', '测试模式下未启用深度语义编码。')
        return None
    if _SEMANTIC_MODEL is not None:
        return _SEMANTIC_MODEL
    if _SEMANTIC_STATUS and _SEMANTIC_STATUS.get('backend') == 'unavailable':
        return None

    sentence_model_name = os.environ.get('SEMANTIC_ST_MODEL_NAME', 'paraphrase-multilingual-MiniLM-L12-v2')
    try:
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer(sentence_model_name)
        _SEMANTIC_MODEL = {'backend': 'sentence-transformers', 'name': sentence_model_name, 'model': model}
        _SEMANTIC_STATUS = _semantic_status(True, 'sentence-transformers', sentence_model_name, '深度语义编码已启用。')
        return _SEMANTIC_MODEL
    except Exception as exc:
        sentence_error = '%s: %s' % (exc.__class__.__name__, exc)

    fastembed_model_name = os.environ.get('SEMANTIC_MODEL_NAME', 'BAAI/bge-small-zh-v1.5')
    try:
        from fastembed import TextEmbedding
        model = TextEmbedding(model_name=fastembed_model_name)
        _SEMANTIC_MODEL = {'backend': 'fastembed', 'name': fastembed_model_name, 'model': model}
        _SEMANTIC_STATUS = _semantic_status(True, 'fastembed', fastembed_model_name, '深度语义编码已启用。')
        return _SEMANTIC_MODEL
    except Exception as exc:
        fastembed_error = '%s: %s' % (exc.__class__.__name__, exc)

    _SEMANTIC_STATUS = _semantic_status(
        False,
        'unavailable',
        '',
        '当前环境未能加载深度语义模型，系统将自动退回传统查重算法。',
        'sentence-transformers=%s；fastembed=%s' % (sentence_error, fastembed_error),
    )
    return None


def get_semantic_status(teacher=None):
    if _SEMANTIC_STATUS is None:
        get_semantic_model(teacher=teacher)
    if teacher is not None and not _teacher_semantic_enabled(teacher):
        base = _SEMANTIC_STATUS or SEMANTIC_BACKEND_NONE
        return _semantic_status(False, base.get('backend', 'disabled'), base.get('model_name', ''), '深度语义增强当前已关闭。', '教师可在评分策略中重新启用。')
    return _SEMANTIC_STATUS or SEMANTIC_BACKEND_NONE


def compute_semantic_similarity(left_text, right_text, teacher=None):
    model_info = get_semantic_model(teacher=teacher)
    if model_info is None:
        return None
    if not left_text.strip() or not right_text.strip():
        return None

    if model_info['backend'] == 'sentence-transformers':
        embeddings = model_info['model'].encode([left_text[:2000], right_text[:2000]], normalize_embeddings=True)
    else:
        embeddings = list(model_info['model'].embed([left_text[:2000], right_text[:2000]]))

    if len(embeddings) != 2:
        return None
    left_vec, right_vec = embeddings
    numerator = _vector_dot(left_vec, right_vec)
    left_norm = _vector_norm(left_vec)
    right_norm = _vector_norm(right_vec)
    if not left_norm or not right_norm:
        return None
    similarity = numerator / (left_norm * right_norm)
    return max(0.0, min(1.0, similarity))


def encode_semantic_texts(texts, teacher=None):
    model_info = get_semantic_model(teacher=teacher)
    if model_info is None:
        return None
    cleaned = [(item or '').strip()[:2000] for item in texts]
    if not any(cleaned):
        return None

    if model_info['backend'] == 'sentence-transformers':
        return model_info['model'].encode(cleaned, normalize_embeddings=True)
    return list(model_info['model'].embed(cleaned))


def run_similarity_pipeline(submissions, threshold):
    parsed_submissions = [submission for submission in submissions if submission.normalized_content]
    results = []
    teacher = parsed_submissions[0].assignment.course.teacher if parsed_submissions else None
    for left, right in itertools.combinations(parsed_submissions, 2):
        quick_similarity = simhash_similarity(left.simhash, right.simhash)
        if left.detected_type != right.detected_type:
            result = build_result(
                left,
                right,
                '类型不一致',
                0.0,
                quick_similarity,
                '',
                '',
                '文件类型不一致，系统未执行跨模态比对。',
                0,
            )
        elif left.detected_type == 'code':
            result = compare_code_submissions(left, right, quick_similarity)
        else:
            result = compare_text_submissions(left, right, quick_similarity, teacher=teacher)
        result['risk_level'] = risk_level_for_similarity(result['similarity'], threshold)
        results.append(result)
    return sorted(results, key=lambda item: item['similarity'], reverse=True)


def build_result(left, right, algorithm, similarity, quick_similarity, highlight_left, highlight_right, detail, matched_length):
    return {
        'left': left,
        'right': right,
        'algorithm': algorithm,
        'similarity': similarity,
        'quick_similarity': quick_similarity,
        'highlight_left': highlight_left,
        'highlight_right': highlight_right,
        'detail': detail,
        'matched_length': matched_length,
    }


def compare_text_submissions(left, right, quick_similarity, teacher=None):
    tfidf_similarity = compute_tfidf_similarity(left.normalized_content, right.normalized_content)
    semantic_similarity = compute_semantic_similarity(left.extracted_text, right.extracted_text, teacher=teacher)
    if semantic_similarity is None:
        similarity = tfidf_similarity
        algorithm = 'SimHash + TF-IDF + 余弦相似度'
        semantic_text = '未启用'
    else:
        similarity = 0.55 * tfidf_similarity + 0.45 * semantic_similarity
        algorithm = 'SimHash + TF-IDF + 深度语义编码'
        semantic_text = '%.2f%%' % (semantic_similarity * 100)
    common_terms = collect_common_terms(left.normalized_content, right.normalized_content)
    highlight_left, highlight_right, matched_length = extract_text_highlights(left.extracted_text, right.extracted_text)
    detail = '共同关键词：%s；SimHash 粗筛相似度：%.2f%%；TF-IDF 相似度：%.2f%%；深度语义相似度：%s' % (
        '、'.join(common_terms) if common_terms else '无明显高频重合词',
        quick_similarity * 100,
        tfidf_similarity * 100,
        semantic_text,
    )
    return build_result(left, right, algorithm, similarity, quick_similarity, highlight_left, highlight_right, detail, matched_length)


def compare_code_submissions(left, right, quick_similarity):
    left_tokens = left.normalized_content.split()
    right_tokens = right.normalized_content.split()
    token_similarity, left_highlight, right_highlight, matched_length = lcs_similarity(left_tokens, right_tokens)
    ast_similarity, ast_detail = ast_structure_similarity(left.extracted_text, right.extracted_text, left.original_name, right.original_name)
    if ast_similarity is not None:
        similarity = 0.55 * token_similarity + 0.45 * ast_similarity
        algorithm = 'SimHash + Tokenization + LCS + AST'
        detail = '代码令牌长度：%s vs %s；SimHash 粗筛相似度：%.2f%%；令牌相似度：%.2f%%；AST 结构相似度：%.2f%%；%s' % (
            len(left_tokens), len(right_tokens), quick_similarity * 100, token_similarity * 100, ast_similarity * 100, ast_detail
        )
    else:
        similarity = token_similarity
        algorithm = 'SimHash + Tokenization + LCS'
        detail = '代码令牌长度：%s vs %s；SimHash 粗筛相似度：%.2f%%；%s' % (
            len(left_tokens), len(right_tokens), quick_similarity * 100, ast_detail
        )
    return build_result(left, right, algorithm, similarity, quick_similarity, left_highlight, right_highlight, detail, matched_length)


def collect_common_terms(left_text, right_text):
    left_counter = Counter(left_text.split())
    right_counter = Counter(right_text.split())
    overlap = []
    for token in set(left_counter.keys()) & set(right_counter.keys()):
        overlap.append((min(left_counter[token], right_counter[token]), token))
    overlap.sort(reverse=True)
    return [token for _, token in overlap[:8]]


def extract_text_highlights(left_text, right_text):
    matcher = SequenceMatcher(None, left_text, right_text)
    blocks = [block for block in matcher.get_matching_blocks() if block.size >= 12]
    left_fragments = []
    right_fragments = []
    matched_length = 0
    for block in blocks[:5]:
        matched_length += block.size
        left_fragments.append(left_text[block.a:block.a + block.size])
        right_fragments.append(right_text[block.b:block.b + block.size])
    return '\n---\n'.join(left_fragments), '\n---\n'.join(right_fragments), matched_length


class _AstNormalizer(ast.NodeTransformer):
    def visit_Name(self, node):
        return ast.copy_location(ast.Name(id='IDENT', ctx=node.ctx), node)

    def visit_arg(self, node):
        node.arg = 'ARG'
        return node

    def visit_Constant(self, node):
        return ast.copy_location(ast.Constant(value='CONST'), node)


def ast_structure_similarity(left_code, right_code, left_name, right_name):
    if not left_name.lower().endswith('.py') or not right_name.lower().endswith('.py'):
        return None, '当前文件类型未启用 AST 结构比对。'
    try:
        left_tree = _AstNormalizer().visit(ast.parse(left_code or ''))
        right_tree = _AstNormalizer().visit(ast.parse(right_code or ''))
        left_dump = ast.dump(left_tree, annotate_fields=False, include_attributes=False)
        right_dump = ast.dump(right_tree, annotate_fields=False, include_attributes=False)
    except Exception as exc:
        return None, 'AST 结构比对未执行：%s' % exc
    ratio = SequenceMatcher(None, left_dump, right_dump).ratio()
    left_funcs = sorted(node.name for node in ast.walk(left_tree) if isinstance(node, ast.FunctionDef))
    right_funcs = sorted(node.name for node in ast.walk(right_tree) if isinstance(node, ast.FunctionDef))
    detail = '检测到 Python AST 结构比对；函数节点数 %s vs %s。' % (len(left_funcs), len(right_funcs))
    return ratio, detail


def build_code_highlight_html(left_text, right_text):
    left_lines = (left_text or '').splitlines()
    right_lines = (right_text or '').splitlines()
    matcher = SequenceMatcher(None, left_lines, right_lines)
    blocks = [block for block in matcher.get_matching_blocks() if block.size >= 1]
    left_indexes = set()
    right_indexes = set()
    for block in blocks[:12]:
        left_indexes.update(range(block.a, block.a + block.size))
        right_indexes.update(range(block.b, block.b + block.size))
    return render_code_lines(left_lines, left_indexes), render_code_lines(right_lines, right_indexes)


def render_code_lines(lines, highlight_indexes):
    if not lines:
        return '未提取到明显重合代码块。'
    rendered = []
    for index, line in enumerate(lines, start=1):
        body = escape(line) or '&nbsp;'
        css = ' style="background:rgba(255,208,79,.18);"' if (index - 1) in highlight_indexes else ''
        rendered.append('<div%s><span style="display:inline-block;width:2.8rem;color:#8da2c0;">%s</span><code>%s</code></div>' % (css, index, body))
    return ''.join(rendered)


def render_marked_text(text, ranges):
    if not text:
        return '未提取到明显重合片段。'
    normalized = []
    for start, end in sorted(ranges):
        if end <= start:
            continue
        if normalized and start <= normalized[-1][1]:
            normalized[-1][1] = max(normalized[-1][1], end)
        else:
            normalized.append([start, end])

    cursor = 0
    parts = []
    for start, end in normalized:
        if start > cursor:
            parts.append(escape(text[cursor:start]))
        parts.append('<mark>%s</mark>' % escape(text[start:end]))
        cursor = end
    if cursor < len(text):
        parts.append(escape(text[cursor:]))
    return ''.join(parts)


def build_dual_highlight_html(left_submission, right_submission):
    if left_submission.detected_type == 'code':
        return build_code_highlight_html(left_submission.extracted_text, right_submission.extracted_text)
    matcher = SequenceMatcher(None, left_submission.extracted_text or '', right_submission.extracted_text or '')
    blocks = [block for block in matcher.get_matching_blocks() if block.size >= 12]
    left_ranges = [(block.a, block.a + block.size) for block in blocks[:8]]
    right_ranges = [(block.b, block.b + block.size) for block in blocks[:8]]
    return render_marked_text(left_submission.extracted_text or '', left_ranges), render_marked_text(right_submission.extracted_text or '', right_ranges)


def lcs_similarity(left_tokens, right_tokens):
    if not left_tokens or not right_tokens:
        return 0.0, '', '', 0

    max_tokens = 350
    left_sample = left_tokens[:max_tokens]
    right_sample = right_tokens[:max_tokens]
    rows = len(left_sample) + 1
    cols = len(right_sample) + 1
    dp = [[0] * cols for _ in range(rows)]

    for i in range(1, rows):
        for j in range(1, cols):
            if left_sample[i - 1] == right_sample[j - 1]:
                dp[i][j] = dp[i - 1][j - 1] + 1
            else:
                dp[i][j] = max(dp[i - 1][j], dp[i][j - 1])

    lcs_length = dp[-1][-1]
    similarity = (2.0 * lcs_length) / float(len(left_sample) + len(right_sample))
    sequence = []
    i = len(left_sample)
    j = len(right_sample)
    while i > 0 and j > 0:
        if left_sample[i - 1] == right_sample[j - 1]:
            sequence.append(left_sample[i - 1])
            i -= 1
            j -= 1
        elif dp[i - 1][j] >= dp[i][j - 1]:
            i -= 1
        else:
            j -= 1

    sequence.reverse()
    snippet = ' '.join(sequence[:80])
    return similarity, snippet, snippet, lcs_length


def risk_level_for_similarity(similarity, threshold):
    if similarity >= max(threshold, 0.8):
        return 'high'
    if similarity >= max(threshold * 0.75, 0.45):
        return 'medium'
    return 'low'


def integrity_level_for_score(score):
    if score >= 90:
        return 'excellent'
    if score >= 75:
        return 'good'
    if score >= 60:
        return 'watch'
    return 'risk'


def integrity_label(level):
    mapping = {
        'excellent': '优秀',
        'good': '良好',
        'watch': '关注',
        'risk': '风险',
    }
    return mapping.get(level, '未评估')


def review_priority_for_score(score, config):
    if score <= config.urgent_priority_score:
        return 'high', '高优先级复核'
    if score <= config.review_priority_score:
        return 'medium', '中优先级复核'
    return 'low', '常规复核'


def get_scoring_config(teacher):
    from checker.models import ScoringConfig

    if teacher is None:
        return None
    config, _ = ScoringConfig.objects.get_or_create(teacher=teacher)
    return config


def compute_submission_integrity_scores(results, submissions, config=None):
    submissions = list(submissions)
    if config is None:
        teacher = None
        if submissions:
            teacher = submissions[0].assignment.course.teacher
        elif results:
            teacher = results[0].assignment.course.teacher
        config = get_scoring_config(teacher)

    stats = {
        submission.id: {
            'submission': submission,
            'max_similarity': 0.0,
            'sum_similarity': 0.0,
            'pair_count': 0,
            'risk_hits': 0,
            'semantic_hits': 0,
            'code_hits': 0,
        }
        for submission in submissions
    }

    for result in results:
        for submission in (result.left_submission, result.right_submission):
            if submission.id not in stats:
                continue
            item = stats[submission.id]
            item['max_similarity'] = max(item['max_similarity'], result.similarity)
            item['sum_similarity'] += result.similarity
            item['pair_count'] += 1
            if result.risk_level == 'high':
                item['risk_hits'] += 2
            elif result.risk_level == 'medium':
                item['risk_hits'] += 1
            if '深度语义编码' in result.algorithm:
                item['semantic_hits'] += 1
            if 'AST' in result.algorithm or 'LCS' in result.algorithm:
                item['code_hits'] += 1

    output = {}
    for submission_id, item in stats.items():
        submission = item['submission']
        pair_count = item['pair_count'] or 1
        avg_similarity = item['sum_similarity'] / float(pair_count) if item['pair_count'] else 0.0
        score = 100.0
        deductions = []

        def apply_deduction(key, label, amount, detail):
            deductions.append({
                'key': key,
                'label': label,
                'amount': round(amount, 2),
                'detail': detail,
            })
            return amount

        score -= apply_deduction(
            'max_similarity',
            '最高相似度扣分',
            item['max_similarity'] * (config.max_similarity_weight if config else 52.0),
            '最高命中相似度 %.2f%%，用于识别最强疑似重复。' % (item['max_similarity'] * 100),
        )
        score -= apply_deduction(
            'average_similarity',
            '平均相似度扣分',
            avg_similarity * (config.average_similarity_weight if config else 22.0),
            '平均相似度 %.2f%%，用于反映该提交在全部比对中的整体重复趋势。' % (avg_similarity * 100),
        )
        score -= apply_deduction(
            'risk_hits',
            '风险命中扣分',
            item['risk_hits'] * (config.risk_hit_weight if config else 4.5),
            '高/中风险结果累计命中 %s 次。' % item['risk_hits'],
        )
        score -= apply_deduction(
            'semantic_hits',
            '语义改写扣分',
            item['semantic_hits'] * (config.semantic_hit_weight if config else 2.5),
            '检测到语义改写或深度语义增强命中 %s 次。' % item['semantic_hits'],
        )
        if submission.parse_status == 'failed':
            score -= apply_deduction(
                'parse_status',
                '解析失败扣分',
                config.parse_failure_penalty if config else 12,
                '文件解析失败，可能影响查重完整性，需要人工补查。',
            )
        short_text_threshold = config.short_text_threshold if config else 80
        if submission.detected_type == 'text' and submission.word_count and submission.word_count < short_text_threshold:
            score -= apply_deduction(
                'short_text',
                '短文本扣分',
                config.short_text_penalty if config else 4,
                '文本字数 %s，低于建议阈值 %s，结果稳定性较弱。' % (submission.word_count, short_text_threshold),
            )
        score = max(0.0, min(100.0, score))
        level = integrity_level_for_score(score)
        review_priority, review_priority_label = review_priority_for_score(score, config) if config else ('medium', '中优先级复核')
        reasons = [
            '最高相似度 %.2f%%' % (item['max_similarity'] * 100),
            '平均相似度 %.2f%%' % (avg_similarity * 100),
            '风险命中 %s 次' % item['risk_hits'],
        ]
        if item['semantic_hits']:
            reasons.append('语义改写相关命中 %s 次' % item['semantic_hits'])
        if item['code_hits'] and submission.detected_type == 'code':
            reasons.append('代码结构比对命中 %s 次' % item['code_hits'])
        output[submission_id] = {
            'score': round(score, 2),
            'level': level,
            'label': integrity_label(level),
            'note': '；'.join(reasons) + '。',
            'metrics': {
                'max_similarity': round(item['max_similarity'], 4),
                'average_similarity': round(avg_similarity, 4),
                'risk_hits': item['risk_hits'],
                'semantic_hits': item['semantic_hits'],
                'code_hits': item['code_hits'],
            },
            'deductions': deductions,
            'formula': '100 - 最高相似度扣分 - 平均相似度扣分 - 风险命中扣分 - 语义改写扣分 - 其他补充扣分',
            'review_priority': review_priority,
            'review_priority_label': review_priority_label,
        }
    return output


def build_relationship_graph(results, limit=24):
    edge_map = {}
    nodes = {}
    for item in results:
        left_name = item.left_submission.student.username
        right_name = item.right_submission.student.username
        nodes[left_name] = {'id': left_name, 'label': left_name}
        nodes[right_name] = {'id': right_name, 'label': right_name}
        key = tuple(sorted([left_name, right_name]))
        entry = edge_map.setdefault(
            key,
            {
                'from': key[0],
                'to': key[1],
                'max_similarity': 0.0,
                'count': 0,
            },
        )
        entry['max_similarity'] = max(entry['max_similarity'], item.similarity)
        entry['count'] += 1

    edges = []
    for entry in edge_map.values():
        label = '%.0f%%' % (entry['max_similarity'] * 100)
        if entry['count'] > 1:
            label += ' / %s次' % entry['count']
        edges.append({
            'from': entry['from'],
            'to': entry['to'],
            'label': label,
            'value': max(1, int(entry['max_similarity'] * 14)) + entry['count'],
        })
    edges.sort(key=lambda item: item['value'], reverse=True)
    return {'nodes': list(nodes.values()), 'edges': edges[:limit]}


def split_sentences(text):
    text = (text or '').strip()
    if not text:
        return []
    parts = re.split(r'(?<=[。！？!?；;.\n])', text)
    return [item.strip() for item in parts if item and item.strip()]


def split_paragraphs(text):
    parts = re.split(r'\n{2,}', (text or '').strip())
    return [item.strip() for item in parts if item and item.strip()]


def ratio_to_level(score):
    if score >= 0.85:
        return '高'
    if score >= 0.68:
        return '中'
    return '低'


def extract_suspicious_items(result):
    if result.left_submission.detected_type == 'code':
        return extract_code_suspicious_items(result)
    return extract_text_suspicious_items(result)


def extract_text_suspicious_items(result):
    left_sentences = split_sentences(result.left_submission.extracted_text)
    right_sentences = split_sentences(result.right_submission.extracted_text)
    semantic_embeddings = None
    teacher = result.assignment.course.teacher
    if left_sentences and right_sentences:
        try:
            semantic_embeddings = encode_semantic_texts(left_sentences + right_sentences, teacher=teacher)
        except TypeError:
            semantic_embeddings = encode_semantic_texts(left_sentences + right_sentences)

    items = []
    left_vectors = []
    right_vectors = []
    if semantic_embeddings is not None:
        left_vectors = semantic_embeddings[:len(left_sentences)]
        right_vectors = semantic_embeddings[len(left_sentences):]

    for left_index, left_sentence in enumerate(left_sentences):
        if len(left_sentence) < 12:
            continue
        best_ratio = 0.0
        best_right = ''
        best_overlap = []
        best_semantic = None
        best_lexical = 0.0
        best_mode = '关键词复用'
        for right_index, right_sentence in enumerate(right_sentences):
            if len(right_sentence) < 12:
                continue
            lexical_ratio = SequenceMatcher(None, left_sentence, right_sentence).ratio()
            overlap = sorted(set(normalize_text(left_sentence).split()) & set(normalize_text(right_sentence).split()))
            semantic_ratio = None
            if len(left_vectors) > left_index and len(right_vectors) > right_index:
                semantic_ratio = max(0.0, min(1.0, _vector_dot(left_vectors[left_index], right_vectors[right_index])))
            keyword_factor = min(len(overlap) / 6.0, 1.0)
            if semantic_ratio is None:
                composite_ratio = min(1.0, lexical_ratio * 0.75 + keyword_factor * 0.25)
            else:
                composite_ratio = min(1.0, lexical_ratio * 0.45 + semantic_ratio * 0.4 + keyword_factor * 0.15)

            mode = '关键词复用'
            if semantic_ratio is not None and semantic_ratio >= 0.8 and lexical_ratio < 0.62:
                mode = '语义改写疑似'
            elif lexical_ratio >= 0.78:
                mode = '连续语句复用'
            elif len(overlap) >= 4:
                mode = '关键词集中重合'

            if composite_ratio > best_ratio:
                best_ratio = composite_ratio
                best_right = right_sentence
                best_overlap = overlap
                best_semantic = semantic_ratio
                best_lexical = lexical_ratio
                best_mode = mode
        if best_ratio >= 0.55 and best_right:
            reason_parts = [
                '句级综合相似度 %.2f%%' % (best_ratio * 100),
                '重复强度评估为%s' % ratio_to_level(best_ratio),
            ]
            reason_parts.append('词汇相似度 %.2f%%' % (best_lexical * 100))
            if best_semantic is not None:
                reason_parts.append('语义相似度 %.2f%%' % (best_semantic * 100))
            if best_overlap:
                reason_parts.append('重合关键词：%s' % '、'.join(best_overlap[:6]))
            if len(left_sentence) >= 30 and len(best_right) >= 30:
                reason_parts.append('存在较长表达连续复用痕迹')
            items.append({
                'left': left_sentence,
                'right': best_right,
                'score': best_ratio,
                'reason': '；'.join(reason_parts) + '。',
                'overlap_terms': best_overlap[:6],
                'lexical_score': best_lexical,
                'semantic_score': best_semantic,
                'mode': best_mode,
            })
    items.sort(key=lambda item: item['score'], reverse=True)
    return items[:8]


def extract_code_suspicious_items(result):
    left_tokens = result.left_submission.normalized_content.split()
    right_tokens = result.right_submission.normalized_content.split()
    reason_parts = [
        '代码令牌序列存在明显重合',
        '该结果更偏向结构级而非字面级相似',
    ]
    ast_similarity, ast_detail = ast_structure_similarity(
        result.left_submission.extracted_text,
        result.right_submission.extracted_text,
        result.left_submission.original_name,
        result.right_submission.original_name,
    )
    if result.quick_similarity >= 0.75:
        reason_parts.append('粗筛结果较高，疑似存在变量改名或格式规避')
    if result.matched_length >= 25:
        reason_parts.append('关键逻辑片段连续复用长度较大')
    if ast_similarity is not None:
        reason_parts.append('AST 结构相似度 %.2f%%' % (ast_similarity * 100))
    reason_parts.append(ast_detail)
    return [{
        'left': ' '.join(left_tokens[:60]) or '无',
        'right': ' '.join(right_tokens[:60]) or '无',
        'score': result.similarity,
        'reason': '；'.join(reason_parts) + '。',
        'overlap_terms': [],
        'lexical_score': result.similarity,
        'semantic_score': ast_similarity,
        'mode': '代码结构复用',
    }]


def extract_paragraph_matches(left_text, right_text):
    left_paragraphs = split_paragraphs(left_text)
    right_paragraphs = split_paragraphs(right_text)
    matches = []
    for left_para in left_paragraphs:
        if len(left_para) < 25:
            continue
        best_ratio = 0.0
        best_right = ''
        for right_para in right_paragraphs:
            if len(right_para) < 25:
                continue
            ratio = SequenceMatcher(None, left_para, right_para).ratio()
            if ratio > best_ratio:
                best_ratio = ratio
                best_right = right_para
        if best_ratio >= 0.5 and best_right:
            matches.append({
                'left': left_para[:220],
                'right': best_right[:220],
                'score': best_ratio,
            })
    matches.sort(key=lambda item: item['score'], reverse=True)
    return matches[:4]


def build_metric_panels(result):
    tfidf_similarity = None
    semantic_similarity = None
    sentence_peak = None
    semantic_rewrite_count = None

    if result.left_submission.detected_type == 'text':
        suspicious_items = extract_text_suspicious_items(result)
        tfidf_similarity = compute_tfidf_similarity(
            result.left_submission.normalized_content,
            result.right_submission.normalized_content,
        )
        semantic_similarity = compute_semantic_similarity(
            result.left_submission.extracted_text,
            result.right_submission.extracted_text,
        )
        if suspicious_items:
            sentence_peak = suspicious_items[0]['score']
            semantic_rewrite_count = len([item for item in suspicious_items if item.get('mode') == '语义改写疑似'])

    semantic_status = get_semantic_status()
    return [
        {
            'label': 'SimHash 粗筛',
            'value': result.quick_similarity,
            'desc': '用于批量任务中的相似对快速粗筛。',
        },
        {
            'label': '精查结果',
            'value': result.similarity,
            'desc': '综合文本或代码专用算法得出的最终分值。',
        },
        {
            'label': 'TF-IDF 语义向量',
            'value': tfidf_similarity,
            'desc': '衡量关键词权重与主题词向量重合度。',
        },
        {
            'label': '深度语义编码',
            'value': semantic_similarity,
            'desc': semantic_status['message'] if not semantic_status['enabled'] else '使用预训练句向量衡量语义相近程度。',
        },
        {
            'label': '句级峰值',
            'value': sentence_peak,
            'desc': '逐句分析中最高可疑项的综合得分。',
        },
        {
            'label': '语义改写命中',
            'value': None if semantic_rewrite_count is None else min(1.0, semantic_rewrite_count / 5.0),
            'desc': '用于表示报告中被识别为“语义改写疑似”的重点句段数量。',
        },
    ]


def build_evidence_summary(result, suspicious_items, common_terms):
    evidence = [
        {
            'title': '重合关键词',
            'value': '、'.join(common_terms[:6]) if common_terms else '未发现明显高频共词',
            'desc': '来自双方预处理后的高频共现词项。',
        },
        {
            'title': '连续匹配长度',
            'value': str(result.matched_length),
            'desc': '基于文本匹配片段或代码令牌序列计算。',
        },
        {
            'title': '可疑句段数',
            'value': str(len(suspicious_items)),
            'desc': '逐句或逐结构分析后筛出的重点可疑项数量。',
        },
    ]
    if result.left_submission.detected_type == 'text':
        evidence.append({
            'title': '分析模式',
            'value': '文本双模态',
            'desc': '结合词向量特征、句级对齐和可选语义编码。',
        })
    else:
        evidence.append({
            'title': '分析模式',
            'value': '代码结构比对',
            'desc': '结合令牌归一化、SimHash 粗筛和 LCS 结构相似度。',
        })
    return evidence


def build_report_analysis(result):
    left = result.left_submission
    right = result.right_submission
    common_terms = collect_common_terms(left.normalized_content, right.normalized_content)
    suspicious_items = extract_suspicious_items(result)
    paragraph_matches = extract_paragraph_matches(left.extracted_text, right.extracted_text) if left.detected_type == 'text' else []
    semantic_status = get_semantic_status(result.assignment.course.teacher)
    left_html, right_html = build_dual_highlight_html(left, right)
    semantic_hits = [item for item in suspicious_items if item.get('mode') == '语义改写疑似']
    integrity_snapshot = compute_submission_integrity_scores([result], [left, right])
    if left.integrity_score is not None:
        integrity_snapshot[left.id].update({
            'score': left.integrity_score,
            'level': left.integrity_level,
            'label': integrity_label(left.integrity_level),
            'note': left.integrity_note or integrity_snapshot[left.id].get('note', ''),
        })
    if right.integrity_score is not None:
        integrity_snapshot[right.id].update({
            'score': right.integrity_score,
            'level': right.integrity_level,
            'label': integrity_label(right.integrity_level),
            'note': right.integrity_note or integrity_snapshot[right.id].get('note', ''),
        })
    return {
        'summary': generate_summary(result, semantic_status),
        'common_terms': common_terms,
        'suspicious_items': suspicious_items,
        'signals': generate_signals(result, common_terms, suspicious_items, paragraph_matches, semantic_status),
        'plagiarism_types': classify_plagiarism_types(result, common_terms, suspicious_items, paragraph_matches),
        'judgement': generate_judgement(result),
        'advice': generate_advice(result, semantic_status),
        'metric_panels': build_metric_panels(result),
        'evidence_summary': build_evidence_summary(result, suspicious_items, common_terms),
        'paragraph_matches': paragraph_matches,
        'semantic_status': semantic_status,
        'semantic_hits': semantic_hits,
        'integrity_left': integrity_snapshot.get(left.id),
        'integrity_right': integrity_snapshot.get(right.id),
        'left_highlight_html': left_html,
        'right_highlight_html': right_html,
    }


def generate_summary(result, semantic_status):
    if result.left_submission.detected_type == 'code':
        return '系统将两份代码先做令牌化归一，再通过 SimHash 粗筛与 LCS 结构比对完成查重，适合识别变量改名、格式调整后的结构复用。'
    if semantic_status['enabled']:
        return '系统已对文本同时执行关键词向量分析、句级对齐分析和深度语义编码分析，并将多路结果融合为最终相似度，用于提高对改写型抄袭的识别能力。'
    return '系统已对文本执行 SimHash 粗筛、TF-IDF 向量比对和逐句相似分析；由于当前环境未加载深度语义模型，结果以传统文本特征与句级证据为主。'


def generate_signals(result, common_terms, suspicious_items, paragraph_matches, semantic_status):
    signals = [
        '精查相似度为 %s，粗筛相似度为 %s。' % ('%.2f%%' % (result.similarity * 100), '%.2f%%' % (result.quick_similarity * 100)),
        '系统提取到的有效匹配长度为 %s。' % result.matched_length,
    ]
    if common_terms:
        signals.append('双方高频重合关键词包括：%s。' % '、'.join(common_terms[:6]))
    if suspicious_items:
        signals.append('逐项分析共命中 %s 个重点可疑项，最高单项得分为 %.2f%%。' % (len(suspicious_items), suspicious_items[0]['score'] * 100))
    if paragraph_matches:
        signals.append('检测到 %s 组段落级相似片段，存在长段复用迹象。' % len(paragraph_matches))
    semantic_rewrite_hits = len([item for item in suspicious_items if item.get('mode') == '语义改写疑似'])
    if semantic_rewrite_hits:
        signals.append('深度语义分析识别出 %s 处疑似改写型重复，说明双方可能进行了同义改写或语序调整。' % semantic_rewrite_hits)
    if result.left_submission.detected_type == 'code':
        signals.append('代码分析重点在于识别变量改名、格式调整后仍保留的结构性相似。')
    elif semantic_status['enabled']:
        signals.append('当前环境已启用深度语义编码，可对同义改写、句式改写等情况提供额外参考。')
    else:
        signals.append('当前环境未启用深度语义编码，文本判断主要依赖关键词、片段和句级证据。')
    return signals


def generate_judgement(result):
    if result.risk_level == 'high':
        return '当前结果属于高风险重复。系统同时检测到较强的整体相似度与局部可疑证据，建议教师优先复核原文、提交时间和学生说明。'
    if result.risk_level == 'medium':
        return '当前结果属于中风险重复。双方存在较明显相似痕迹，但仍可能包含公共模板、固定术语或题目限制带来的正常重合。'
    return '当前结果属于低风险重复。系统检测到一定程度相似，但局部证据不足以支撑直接认定抄袭。'


def generate_advice(result, semantic_status):
    advice = [
        '建议结合原始文件全文、任务要求和本页逐项可疑分析进行人工复核。',
        '建议核对两份作业的提交时间、课程模板和是否存在公开参考资料。',
    ]
    if result.left_submission.detected_type == 'code':
        advice.append('对代码作业，重点检查函数结构、流程控制、循环条件与关键逻辑是否一致。')
    else:
        advice.append('对文本作业，重点检查长句改写、结论表述和专业术语集中重合情况。')
        if not semantic_status['enabled']:
            advice.append('如需进一步识别改写型抄袭，可在部署环境补齐深度语义模型依赖后重新执行查重。')
    return advice


def classify_plagiarism_types(result, common_terms, suspicious_items, paragraph_matches):
    labels = []
    if result.left_submission.detected_type == 'code':
        if result.similarity >= 0.8:
            labels.append('代码结构高度重合')
        if result.quick_similarity >= 0.75:
            labels.append('疑似变量改名或格式规避')
        if result.matched_length >= 25:
            labels.append('关键逻辑片段连续复用')
    else:
        if result.similarity >= 0.8:
            labels.append('长段落高度复用')
        if len(common_terms) >= 4:
            labels.append('关键词集中重合')
        if paragraph_matches:
            labels.append('段落级连续复用')
        if suspicious_items and suspicious_items[0]['score'] >= 0.8:
            labels.append('逐句改写痕迹明显')
    if not labels:
        labels.append('存在一般性相似痕迹')
    return labels


def build_task_analysis(task, results):
    results = list(results)
    submissions = list(task.assignment.submissions.select_related('student'))
    risk_counts = {'high': 0, 'medium': 0, 'low': 0}
    student_scores = defaultdict(float)
    algorithm_mix = Counter()
    semantic_result_count = 0

    for item in results:
        risk_counts[item.risk_level] += 1
        algorithm_mix[item.algorithm] += 1
        if '深度语义编码' in item.algorithm:
            semantic_result_count += 1
        weight = {'high': 3.0, 'medium': 2.0, 'low': 1.0}[item.risk_level]
        student_scores[item.left_submission.student.username] += weight
        student_scores[item.right_submission.student.username] += weight
    graph = build_relationship_graph(results)

    flagged_students = [
        {'name': name, 'score': score}
        for name, score in sorted(student_scores.items(), key=lambda pair: pair[1], reverse=True)[:6]
    ]
    risk_ranking = [
        {
            'students': '%s vs %s' % (item.left_submission.student.username, item.right_submission.student.username),
            'similarity': item.similarity,
            'risk_level': item.risk_level,
            'id': item.id,
        }
        for item in results[:6]
    ]
    integrity_scores = compute_submission_integrity_scores(results, submissions)
    integrity_ranking = []
    for submission in submissions:
        snapshot = integrity_scores.get(submission.id)
        if snapshot:
            integrity_ranking.append({
                'student': submission.student.username,
                'score': snapshot['score'],
                'label': snapshot['label'],
            })
    integrity_ranking.sort(key=lambda item: item['score'], reverse=True)

    return {
        'risk_counts': risk_counts,
        'top_result': results[0] if results else None,
        'recommendations': [
            '优先人工复核高风险结果，并核对原始提交时间与课程说明。',
            '结合公共模板、参考资料和题目约束判断是否属于合理重合。',
            '对文本类关注长段复用与逐句改写，对代码类关注结构与关键逻辑。',
        ],
        'flagged_students': flagged_students,
        'risk_ranking': risk_ranking,
        'algorithm_mix': [
            {'label': label, 'count': count}
            for label, count in algorithm_mix.most_common()
        ],
        'semantic_result_count': semantic_result_count,
        'graph_nodes': graph['nodes'],
        'graph_edges': graph['edges'],
        'integrity_ranking': integrity_ranking[:10],
    }


def export_result_report_text(result, analysis):
    sections = [
        '智能查重分析报告',
        '=' * 40,
        '作业：%s' % result.assignment.title,
        '学生对：%s vs %s' % (result.left_submission.student.username, result.right_submission.student.username),
        '粗筛相似度：%.2f%%' % (result.quick_similarity * 100),
        '精查相似度：%.2f%%' % (result.similarity * 100),
        '风险等级：%s' % result.get_risk_level_display(),
        '算法：%s' % result.algorithm,
        '',
        '一、系统摘要',
        analysis['summary'],
        '',
        '二、深度语义状态',
        '%s（%s）' % (analysis['semantic_status']['message'], analysis['semantic_status'].get('model_name') or '未加载模型'),
        '',
        '三、疑似抄袭类型',
        '；'.join(analysis['plagiarism_types']),
        '',
        '四、指标分解',
    ]
    for item in analysis['metric_panels']:
        value = '未启用' if item['value'] is None else '%.2f%%' % (item['value'] * 100)
        sections.extend([
            '%s：%s' % (item['label'], value),
            '说明：%s' % item['desc'],
        ])
    sections.extend([
        '',
        '五、智能评分建议',
        '左侧学生：%s 分（%s） %s' % (
            analysis.get('integrity_left', {}).get('score', 0),
            analysis.get('integrity_left', {}).get('label', '未评估'),
            analysis.get('integrity_left', {}).get('note', ''),
        ),
        '左侧复核优先级：%s' % analysis.get('integrity_left', {}).get('review_priority_label', '未评估'),
        '右侧学生：%s 分（%s） %s' % (
            analysis.get('integrity_right', {}).get('score', 0),
            analysis.get('integrity_right', {}).get('label', '未评估'),
            analysis.get('integrity_right', {}).get('note', ''),
        ),
        '右侧复核优先级：%s' % analysis.get('integrity_right', {}).get('review_priority_label', '未评估'),
        '',
        '左侧学生评分拆解：',
    ])
    for item in analysis.get('integrity_left', {}).get('deductions', []):
        if item.get('amount'):
            sections.append('- %s：-%s（%s）' % (item['label'], item['amount'], item['detail']))
    sections.extend([
        '',
        '右侧学生评分拆解：',
    ])
    for item in analysis.get('integrity_right', {}).get('deductions', []):
        if item.get('amount'):
            sections.append('- %s：-%s（%s）' % (item['label'], item['amount'], item['detail']))
    sections.extend([
        '',
        '六、逐项可疑分析',
    ])
    for index, item in enumerate(analysis['suspicious_items'], start=1):
        sections.extend([
            '%s. 可疑项（%.2f%%，%s）' % (index, item['score'] * 100, item.get('mode', '一般相似')),
            '左侧：%s' % item['left'],
            '右侧：%s' % item['right'],
            '原因：%s' % item['reason'],
            '',
        ])
    if analysis['paragraph_matches']:
        sections.extend(['七、段落级复用片段'])
        for index, item in enumerate(analysis['paragraph_matches'], start=1):
            sections.extend([
                '%s. 段落命中 %.2f%%' % (index, item['score'] * 100),
                '左侧：%s' % item['left'],
                '右侧：%s' % item['right'],
                '',
            ])
    else:
        sections.extend(['七、段落级复用片段', '未提取到显著段落级复用证据。', ''])
    if analysis['semantic_hits']:
        sections.extend(['八、语义改写证据'])
        for index, item in enumerate(analysis['semantic_hits'], start=1):
            sections.extend([
                '%s. 语义改写疑似 %.2f%%' % (index, item['score'] * 100),
                '左侧：%s' % item['left'],
                '右侧：%s' % item['right'],
                '词汇相似度：%.2f%%' % (item.get('lexical_score', 0.0) * 100),
                '语义相似度：%.2f%%' % (item.get('semantic_score', 0.0) * 100),
                '',
            ])
    else:
        sections.extend(['八、语义改写证据', '未识别到明显语义改写型重复。', ''])
    sections.extend(['九、可疑依据'])
    sections.extend(['- ' + item for item in analysis['signals']])
    sections.extend(['', '十、系统判断', analysis['judgement'], '', '十一、复核建议'])
    sections.extend(['- ' + item for item in analysis['advice']])
    sections.extend(['', '十二、相似片段（左）', result.highlight_left or '未提取到明显重合片段。', '', '十三、相似片段（右）', result.highlight_right or '未提取到明显重合片段。'])
    return '\n'.join(sections)


def export_bulk_reports_zip(results):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, 'w', zipfile.ZIP_DEFLATED) as archive:
        summary_lines = ['报告ID,作业,学生对,风险等级,精查相似度,复核优先级']
        for result in results:
            analysis = build_report_analysis(result)
            left_priority = analysis.get('integrity_left', {}).get('review_priority_label', '未评估')
            summary_lines.append(
                '%s,%s,%s vs %s,%s,%.2f%%,%s' % (
                    result.id,
                    result.assignment.title,
                    result.left_submission.student.username,
                    result.right_submission.student.username,
                    result.get_risk_level_display(),
                    result.similarity * 100,
                    left_priority,
                )
            )
            report_text = export_result_report_text(result, analysis)
            archive.writestr('reports/report_%s.txt' % result.id, report_text.encode('utf-8'))
        archive.writestr('summary.csv', '\n'.join(summary_lines).encode('utf-8-sig'))
    return buffer.getvalue()


def export_task_report_text(task, results):
    results = list(results)
    analysis = build_task_analysis(task, results)
    lines = [
        '班级查重任务汇总报告',
        '=' * 40,
        '任务编号：%s' % task.id,
        '作业：%s' % task.assignment.title,
        '课程：%s' % task.assignment.course.name,
        '任务摘要：%s' % (task.summary or '无'),
        '算法策略：%s' % task.algorithm_summary,
        '',
        '一、结果概览',
        '提交数：%s' % task.submission_count,
        '可疑对数：%s' % task.suspicious_pairs_count,
        '最高相似度：%.2f%%' % (task.highest_similarity * 100),
        '平均相似度：%.2f%%' % (task.average_similarity * 100),
        '',
        '二、风险分布',
        '高风险：%s' % analysis['risk_counts']['high'],
        '中风险：%s' % analysis['risk_counts']['medium'],
        '低风险：%s' % analysis['risk_counts']['low'],
        '',
        '三、重点学生',
    ]
    for item in analysis['flagged_students']:
        lines.append('- %s：风险参与度 %.1f' % (item['name'], item['score']))
    lines.extend(['', '四、复核建议'])
    lines.extend(['- ' + item for item in analysis['recommendations']])
    lines.extend(['', '五、结果明细'])
    for index, item in enumerate(results, start=1):
        lines.append('%s. %s vs %s | 风险：%s | 精查：%.2f%% | 粗筛：%.2f%% | 算法：%s' % (
            index,
            item.left_submission.student.username,
            item.right_submission.student.username,
            item.get_risk_level_display(),
            item.similarity * 100,
            item.quick_similarity * 100,
            item.algorithm,
        ))
    return '\n'.join(lines)


def build_pdf_bytes(title, lines):
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=A4, leftMargin=36, rightMargin=36, topMargin=36, bottomMargin=36)
    styles = getSampleStyleSheet()
    try:
        pdfmetrics.registerFont(UnicodeCIDFont('STSong-Light'))
        styles['Title'].fontName = 'STSong-Light'
        styles['BodyText'].fontName = 'STSong-Light'
    except Exception:
        pass
    story = [Paragraph(escape(title), styles['Title']), Spacer(1, 12)]
    for line in lines:
        paragraph = escape(line).replace('\n', '<br/>')
        story.append(Paragraph(paragraph or '&nbsp;', styles['BodyText']))
        story.append(Spacer(1, 6))
    doc.build(story)
    return buffer.getvalue()


def export_result_report_pdf(result, analysis):
    text = export_result_report_text(result, analysis)
    return build_pdf_bytes('智能查重分析报告', text.split('\n'))


def export_task_report_pdf(task, results):
    text = export_task_report_text(task, results)
    return build_pdf_bytes('班级查重任务汇总报告', text.split('\n'))


def export_result_report_excel(result, analysis):
    from openpyxl import Workbook
    workbook = Workbook()
    sheet = workbook.active
    sheet.title = '查重报告'
    rows = [
        ('作业', result.assignment.title),
        ('学生对', '%s vs %s' % (result.left_submission.student.username, result.right_submission.student.username)),
        ('算法', result.algorithm),
        ('粗筛相似度', result.quick_similarity),
        ('精查相似度', result.similarity),
        ('风险等级', result.get_risk_level_display()),
        ('系统摘要', analysis['summary']),
        ('系统判断', analysis['judgement']),
    ]
    for row in rows:
        sheet.append(row)
    sheet.append(())
    sheet.append(('疑似抄袭类型', '说明'))
    for item in analysis['plagiarism_types']:
        sheet.append((item, ''))
    sheet2 = workbook.create_sheet('可疑项')
    sheet2.append(['序号', '模式', '综合相似度', '词汇相似度', '语义/结构相似度', '左侧片段', '右侧片段', '原因'])
    for index, item in enumerate(analysis['suspicious_items'], start=1):
        sheet2.append([
            index,
            item.get('mode', ''),
            item.get('score', 0.0),
            item.get('lexical_score') if item.get('lexical_score') is not None else '',
            item.get('semantic_score') if item.get('semantic_score') is not None else '',
            item.get('left', ''),
            item.get('right', ''),
            item.get('reason', ''),
        ])
    buffer = io.BytesIO()
    workbook.save(buffer)
    return buffer.getvalue()


def export_task_report_excel(task, results):
    from openpyxl import Workbook
    workbook = Workbook()
    sheet = workbook.active
    sheet.title = '任务汇总'
    analysis = build_task_analysis(task, results)
    sheet.append(['任务编号', task.id])
    sheet.append(['作业', task.assignment.title])
    sheet.append(['课程', task.assignment.course.name])
    sheet.append(['状态', task.get_status_display()])
    sheet.append(['提交数', task.submission_count])
    sheet.append(['可疑对数', task.suspicious_pairs_count])
    sheet.append(['最高相似度', task.highest_similarity])
    sheet.append(['平均相似度', task.average_similarity])
    sheet.append(['启用深度语义结果数', analysis['semantic_result_count']])
    detail = workbook.create_sheet('结果明细')
    detail.append(['学生对', '风险', '粗筛', '精查', '算法', '说明'])
    for item in results:
        detail.append([
            '%s vs %s' % (item.left_submission.student.username, item.right_submission.student.username),
            item.get_risk_level_display(),
            item.quick_similarity,
            item.similarity,
            item.algorithm,
            item.detail,
        ])
    buffer = io.BytesIO()
    workbook.save(buffer)
    return buffer.getvalue()
