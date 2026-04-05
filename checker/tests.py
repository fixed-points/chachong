from django.contrib.auth.models import User
from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import TestCase
import numpy as np

from checker.models import (
    Assignment,
    CheckTask,
    ClassMembership,
    ComparisonResult,
    Course,
    Enrollment,
    ScoringConfig,
    Submission,
    TeachingClass,
)
from checker import services
from checker.services import (
    ast_structure_similarity,
    detect_submission_type,
    export_result_report_excel,
    export_result_report_pdf,
    parse_uploaded_file,
    run_similarity_pipeline,
)


class CheckerWorkflowTests(TestCase):
    def setUp(self):
        self.teacher = User.objects.create_user(username='teacher', password='123456')
        self.teacher.profile.role = 'teacher'
        self.teacher.profile.save()
        self.student_a = User.objects.create_user(username='alice', password='123456')
        self.student_b = User.objects.create_user(username='bob', password='123456')

    def test_user_profile_signal(self):
        self.assertEqual(self.student_a.profile.role, 'student')

    def test_text_similarity_pipeline(self):
        course = Course.objects.create(name='软件工程', code='SE101', semester='2025-2026-2', teacher=self.teacher)
        Enrollment.objects.create(course=course, student=self.student_a)
        Enrollment.objects.create(course=course, student=self.student_b)
        assignment = Assignment.objects.create(course=course, title='实验报告', expected_type='text')

        for student, text in (
            (self.student_a, '查重系统会对文本进行分词，然后计算余弦相似度。'),
            (self.student_b, '作业查重系统先做文本分词，再计算余弦相似度。'),
        ):
            uploaded = SimpleUploadedFile('%s.txt' % student.username, text.encode('utf-8'))
            detected = detect_submission_type(uploaded.name, assignment.expected_type)
            parsed = parse_uploaded_file(uploaded, detected)
            Submission.objects.create(
                assignment=assignment,
                student=student,
                file=uploaded,
                original_name=uploaded.name,
                detected_type=detected,
                parse_status=parsed['status'],
                extracted_text=parsed['raw_text'],
                normalized_content=parsed['normalized'],
                parser_note=parsed['note'],
                word_count=parsed['word_count'],
                token_count=parsed['token_count'],
                simhash=parsed['simhash'],
            )

        results = run_similarity_pipeline(list(assignment.submissions.all()), assignment.similarity_threshold)
        self.assertEqual(len(results), 1)
        self.assertGreater(results[0]['similarity'], 0)
        self.assertEqual(results[0]['algorithm'], 'SimHash + TF-IDF + 余弦相似度')

    def test_code_similarity_pipeline(self):
        course = Course.objects.create(name='程序设计', code='CS101', semester='2025-2026-2', teacher=self.teacher)
        Enrollment.objects.create(course=course, student=self.student_a)
        Enrollment.objects.create(course=course, student=self.student_b)
        assignment = Assignment.objects.create(course=course, title='代码作业', expected_type='code')

        for student, code in (
            (self.student_a, 'def add(a, b):\n    return a + b\n'),
            (self.student_b, 'def add(x, y):\n    return x + y\n'),
        ):
            uploaded = SimpleUploadedFile('%s.py' % student.username, code.encode('utf-8'))
            detected = detect_submission_type(uploaded.name, assignment.expected_type)
            parsed = parse_uploaded_file(uploaded, detected)
            Submission.objects.create(
                assignment=assignment,
                student=student,
                file=uploaded,
                original_name=uploaded.name,
                detected_type=detected,
                parse_status=parsed['status'],
                extracted_text=parsed['raw_text'],
                normalized_content=parsed['normalized'],
                parser_note=parsed['note'],
                word_count=parsed['word_count'],
                token_count=parsed['token_count'],
                simhash=parsed['simhash'],
            )

        results = run_similarity_pipeline(list(assignment.submissions.all()), assignment.similarity_threshold)
        self.assertEqual(len(results), 1)
        self.assertGreater(results[0]['similarity'], 0.5)
        self.assertIn('LCS', results[0]['algorithm'])

    def test_check_task_and_result_persistence(self):
        course = Course.objects.create(name='数据结构', code='DS101', semester='2025-2026-2', teacher=self.teacher)
        Enrollment.objects.create(course=course, student=self.student_a)
        Enrollment.objects.create(course=course, student=self.student_b)
        assignment = Assignment.objects.create(course=course, title='课程论文', expected_type='text')

        for student, text in (
            (self.student_a, '文本相似度系统用于批量检测作业重复内容。'),
            (self.student_b, '文本相似度系统可用于批量检测学生作业的重复内容。'),
        ):
            uploaded = SimpleUploadedFile('%s.txt' % student.username, text.encode('utf-8'))
            parsed = parse_uploaded_file(uploaded, 'text')
            Submission.objects.create(
                assignment=assignment,
                student=student,
                file=uploaded,
                original_name=uploaded.name,
                detected_type='text',
                parse_status=parsed['status'],
                extracted_text=parsed['raw_text'],
                normalized_content=parsed['normalized'],
                parser_note=parsed['note'],
                word_count=parsed['word_count'],
                token_count=parsed['token_count'],
                simhash=parsed['simhash'],
            )

        task = CheckTask.objects.create(assignment=assignment, created_by=self.teacher, status='completed', submission_count=2)
        result = run_similarity_pipeline(list(assignment.submissions.all()), assignment.similarity_threshold)[0]
        ComparisonResult.objects.create(
            assignment=assignment,
            task=task,
            left_submission=result['left'],
            right_submission=result['right'],
            algorithm=result['algorithm'],
            similarity=result['similarity'],
            quick_similarity=result['quick_similarity'],
            risk_level=result['risk_level'],
            matched_length=result['matched_length'],
            highlight_left=result['highlight_left'],
            highlight_right=result['highlight_right'],
            detail=result['detail'],
        )
        self.assertEqual(task.results.count(), 1)

    def test_semantic_sentence_analysis_accepts_numpy_embeddings(self):
        course = Course.objects.create(name='语义测试', code='NL101', semester='2025-2026-2', teacher=self.teacher)
        assignment = Assignment.objects.create(course=course, title='语义作业', expected_type='text')

        left = Submission.objects.create(
            assignment=assignment,
            student=self.student_a,
            file=SimpleUploadedFile('alice.txt', b'a'),
            original_name='alice.txt',
            detected_type='text',
            parse_status='parsed',
            extracted_text='系统支持对学生作业进行智能查重分析。',
            normalized_content='系统 支持 学生 作业 智能 查重 分析',
            simhash='1' * 64,
        )
        right = Submission.objects.create(
            assignment=assignment,
            student=self.student_b,
            file=SimpleUploadedFile('bob.txt', b'b'),
            original_name='bob.txt',
            detected_type='text',
            parse_status='parsed',
            extracted_text='平台可以对学生提交内容执行智能相似检测。',
            normalized_content='平台 学生 提交 内容 智能 相似 检测',
            simhash='1' * 64,
        )

        result = ComparisonResult(
            assignment=assignment,
            left_submission=left,
            right_submission=right,
            algorithm='SimHash + TF-IDF + 深度语义编码',
            similarity=0.8,
            quick_similarity=0.7,
            risk_level='high',
            matched_length=30,
        )

        original_encoder = services.encode_semantic_texts
        try:
            services.encode_semantic_texts = lambda texts: np.array([[1.0, 0.0], [0.98, 0.02]])
            items = services.extract_text_suspicious_items(result)
        finally:
            services.encode_semantic_texts = original_encoder

        self.assertTrue(items)
        self.assertIn('semantic_score', items[0])

    def test_python_code_ast_similarity_available(self):
        similarity, detail = ast_structure_similarity(
            'def add(a, b):\n    return a + b\n',
            'def add(x, y):\n    return x + y\n',
            'left.py',
            'right.py',
        )
        self.assertIsNotNone(similarity)
        self.assertGreater(similarity, 0.5)
        self.assertIn('AST', detail)

    def test_export_helpers_generate_binary_content(self):
        course = Course.objects.create(name='导出测试', code='EXP101', semester='2025-2026-2', teacher=self.teacher)
        assignment = Assignment.objects.create(course=course, title='导出作业', expected_type='text')
        left = Submission.objects.create(
            assignment=assignment,
            student=self.student_a,
            file=SimpleUploadedFile('alice.txt', b'a'),
            original_name='alice.txt',
            detected_type='text',
            parse_status='parsed',
            extracted_text='这是左侧文本。',
            normalized_content='左侧 文本',
            simhash='1' * 64,
        )
        right = Submission.objects.create(
            assignment=assignment,
            student=self.student_b,
            file=SimpleUploadedFile('bob.txt', b'b'),
            original_name='bob.txt',
            detected_type='text',
            parse_status='parsed',
            extracted_text='这是右侧文本。',
            normalized_content='右侧 文本',
            simhash='1' * 64,
        )
        result = ComparisonResult.objects.create(
            assignment=assignment,
            left_submission=left,
            right_submission=right,
            algorithm='SimHash + TF-IDF + 余弦相似度',
            similarity=0.66,
            quick_similarity=0.5,
            risk_level='medium',
            matched_length=20,
            highlight_left='左侧片段',
            highlight_right='右侧片段',
        )
        analysis = services.build_report_analysis(result)
        pdf_bytes = export_result_report_pdf(result, analysis)
        xlsx_bytes = export_result_report_excel(result, analysis)
        self.assertTrue(pdf_bytes.startswith(b'%PDF'))
        self.assertGreater(len(xlsx_bytes), 100)

    def test_course_can_sync_students_from_teaching_class(self):
        teaching_class = TeachingClass.objects.create(name='软件一班', code='SE-1', teacher=self.teacher)
        ClassMembership.objects.create(teaching_class=teaching_class, student=self.student_a)
        ClassMembership.objects.create(teaching_class=teaching_class, student=self.student_b)
        course = Course.objects.create(
            name='软件工程',
            code='SE201',
            semester='2025-2026-2',
            teacher=self.teacher,
            teaching_class=teaching_class,
        )

        self.client.login(username='teacher', password='123456')
        response = self.client.get('/courses/%s/sync-class/' % course.id)

        self.assertEqual(response.status_code, 302)
        self.assertEqual(Enrollment.objects.filter(course=course).count(), 2)

    def test_report_analysis_contains_integrity_deductions(self):
        course = Course.objects.create(name='报告评分', code='REP101', semester='2025-2026-2', teacher=self.teacher)
        assignment = Assignment.objects.create(course=course, title='分析报告', expected_type='text')
        left = Submission.objects.create(
            assignment=assignment,
            student=self.student_a,
            file=SimpleUploadedFile('alice.txt', b'a'),
            original_name='alice.txt',
            detected_type='text',
            parse_status='parsed',
            extracted_text='系统会对句子和段落进行查重分析。',
            normalized_content='系统 句子 段落 查重 分析',
            word_count=40,
            simhash='1' * 64,
        )
        right = Submission.objects.create(
            assignment=assignment,
            student=self.student_b,
            file=SimpleUploadedFile('bob.txt', b'b'),
            original_name='bob.txt',
            detected_type='text',
            parse_status='parsed',
            extracted_text='平台支持句子和段落级别的相似度分析。',
            normalized_content='平台 句子 段落 相似度 分析',
            word_count=42,
            simhash='1' * 64,
        )
        result = ComparisonResult.objects.create(
            assignment=assignment,
            left_submission=left,
            right_submission=right,
            algorithm='SimHash + TF-IDF + 深度语义编码',
            similarity=0.72,
            quick_similarity=0.6,
            risk_level='medium',
            matched_length=22,
        )

        analysis = services.build_report_analysis(result)

        self.assertTrue(analysis['integrity_left']['deductions'])
        self.assertIn('formula', analysis['integrity_left'])

    def test_scoring_config_affects_review_priority(self):
        ScoringConfig.objects.create(
            teacher=self.teacher,
            max_similarity_weight=60,
            average_similarity_weight=25,
            risk_hit_weight=5,
            semantic_hit_weight=3,
            parse_failure_penalty=12,
            short_text_penalty=4,
            short_text_threshold=100,
            urgent_priority_score=65,
            review_priority_score=85,
        )
        course = Course.objects.create(name='配置测试', code='CFG101', semester='2025-2026-2', teacher=self.teacher)
        assignment = Assignment.objects.create(course=course, title='策略作业', expected_type='text')
        left = Submission.objects.create(
            assignment=assignment,
            student=self.student_a,
            file=SimpleUploadedFile('alice.txt', b'a'),
            original_name='alice.txt',
            detected_type='text',
            parse_status='parsed',
            extracted_text='查重结果说明文本。',
            normalized_content='查重 结果 说明 文本',
            word_count=50,
            simhash='1' * 64,
        )
        right = Submission.objects.create(
            assignment=assignment,
            student=self.student_b,
            file=SimpleUploadedFile('bob.txt', b'b'),
            original_name='bob.txt',
            detected_type='text',
            parse_status='parsed',
            extracted_text='作业相似度分析文本。',
            normalized_content='作业 相似度 分析 文本',
            word_count=50,
            simhash='1' * 64,
        )
        result = ComparisonResult.objects.create(
            assignment=assignment,
            left_submission=left,
            right_submission=right,
            algorithm='SimHash + TF-IDF + 深度语义编码',
            similarity=0.82,
            quick_similarity=0.7,
            risk_level='high',
            matched_length=30,
        )

        analysis = services.build_report_analysis(result)

        self.assertEqual(analysis['integrity_left']['review_priority'], 'high')

    def test_bulk_report_export_returns_zip(self):
        self.client.login(username='teacher', password='123456')
        course = Course.objects.create(name='报告导出', code='ZIP101', semester='2025-2026-2', teacher=self.teacher)
        assignment = Assignment.objects.create(course=course, title='批量报告', expected_type='text')
        left = Submission.objects.create(
            assignment=assignment,
            student=self.student_a,
            file=SimpleUploadedFile('alice.txt', b'a'),
            original_name='alice.txt',
            detected_type='text',
            parse_status='parsed',
            extracted_text='左侧文本。',
            normalized_content='左侧 文本',
            simhash='1' * 64,
        )
        right = Submission.objects.create(
            assignment=assignment,
            student=self.student_b,
            file=SimpleUploadedFile('bob.txt', b'b'),
            original_name='bob.txt',
            detected_type='text',
            parse_status='parsed',
            extracted_text='右侧文本。',
            normalized_content='右侧 文本',
            simhash='1' * 64,
        )
        result = ComparisonResult.objects.create(
            assignment=assignment,
            left_submission=left,
            right_submission=right,
            algorithm='SimHash + TF-IDF + 余弦相似度',
            similarity=0.61,
            quick_similarity=0.45,
            risk_level='medium',
            matched_length=18,
        )

        response = self.client.post('/reports/', {'bulk_action': 'export', 'selected_reports': [str(result.id)]})

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response['Content-Type'], 'application/zip')

    def test_batch_mark_report_reviewed(self):
        self.client.login(username='teacher', password='123456')
        course = Course.objects.create(name='复核测试', code='RVW101', semester='2025-2026-2', teacher=self.teacher)
        assignment = Assignment.objects.create(course=course, title='复核作业', expected_type='text')
        left = Submission.objects.create(
            assignment=assignment,
            student=self.student_a,
            file=SimpleUploadedFile('alice.txt', b'a'),
            original_name='alice.txt',
            detected_type='text',
            parse_status='parsed',
            extracted_text='左侧文本。',
            normalized_content='左侧 文本',
            simhash='1' * 64,
        )
        right = Submission.objects.create(
            assignment=assignment,
            student=self.student_b,
            file=SimpleUploadedFile('bob.txt', b'b'),
            original_name='bob.txt',
            detected_type='text',
            parse_status='parsed',
            extracted_text='右侧文本。',
            normalized_content='右侧 文本',
            simhash='1' * 64,
        )
        result = ComparisonResult.objects.create(
            assignment=assignment,
            left_submission=left,
            right_submission=right,
            algorithm='SimHash + TF-IDF + 余弦相似度',
            similarity=0.58,
            quick_similarity=0.4,
            risk_level='medium',
            matched_length=10,
        )

        response = self.client.post('/reports/', {'bulk_action': 'reviewed', 'selected_reports': [str(result.id)]})

        self.assertEqual(response.status_code, 302)
        result.refresh_from_db()
        self.assertIsNotNone(result.reviewed_at)
        self.assertEqual(result.reviewed_by, self.teacher)

    def test_class_manage_courses_can_unbind(self):
        self.client.login(username='teacher', password='123456')
        teaching_class = TeachingClass.objects.create(name='软件二班', code='SE-2', teacher=self.teacher)
        course = Course.objects.create(
            name='软件测试',
            code='SE301',
            semester='2025-2026-2',
            teacher=self.teacher,
            teaching_class=teaching_class,
        )

        response = self.client.post('/classes/%s/courses/manage/' % teaching_class.id, {
            'action': 'unbind',
            'courses': [str(course.id)],
        })

        self.assertEqual(response.status_code, 302)
        course.refresh_from_db()
        self.assertIsNone(course.teaching_class)

    def test_semantic_status_can_be_disabled_by_teacher_config(self):
        ScoringConfig.objects.create(teacher=self.teacher, semantic_enabled=False)
        status = services.get_semantic_status(self.teacher)
        self.assertFalse(status['enabled'])
        self.assertIn('关闭', status['message'])
