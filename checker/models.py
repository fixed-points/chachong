from django.conf import settings
from django.db import models
from django.utils import timezone


ROLE_CHOICES = (
    ('teacher', '教师'),
    ('student', '学生'),
)

COURSE_STATUS_CHOICES = (
    ('active', '进行中'),
    ('archived', '已归档'),
)

ASSIGNMENT_TYPE_CHOICES = (
    ('auto', '自动识别'),
    ('text', '文本作业'),
    ('code', '代码作业'),
)

SUBMISSION_TYPE_CHOICES = (
    ('text', '文本'),
    ('code', '代码'),
    ('unknown', '未知'),
)

PARSE_STATUS_CHOICES = (
    ('parsed', '解析成功'),
    ('partial', '部分解析'),
    ('failed', '解析失败'),
)

TASK_STATUS_CHOICES = (
    ('pending', '待执行'),
    ('running', '执行中'),
    ('completed', '已完成'),
    ('failed', '失败'),
)

RISK_LEVEL_CHOICES = (
    ('low', '低风险'),
    ('medium', '中风险'),
    ('high', '高风险'),
)

INTEGRITY_LEVEL_CHOICES = (
    ('excellent', '优秀'),
    ('good', '良好'),
    ('watch', '关注'),
    ('risk', '风险'),
)


class UserProfile(models.Model):
    user = models.OneToOneField(settings.AUTH_USER_MODEL, on_delete=models.CASCADE, related_name='profile')
    role = models.CharField(max_length=20, choices=ROLE_CHOICES, default='student')

    def __str__(self):
        return '%s(%s)' % (self.user.username, self.get_role_display())


class Course(models.Model):
    name = models.CharField(max_length=100)
    code = models.CharField(max_length=20, unique=True)
    semester = models.CharField(max_length=50, blank=True)
    description = models.TextField(blank=True)
    status = models.CharField(max_length=20, choices=COURSE_STATUS_CHOICES, default='active')
    teaching_class = models.ForeignKey(
        'TeachingClass',
        null=True,
        blank=True,
        on_delete=models.SET_NULL,
        related_name='courses',
    )
    teacher = models.ForeignKey(settings.AUTH_USER_MODEL, on_delete=models.CASCADE, related_name='teaching_courses')
    created_at = models.DateTimeField(default=timezone.now)

    class Meta:
        ordering = ['-created_at']

    def __str__(self):
        return '%s(%s)' % (self.name, self.code)


class TeachingClass(models.Model):
    name = models.CharField(max_length=100)
    code = models.CharField(max_length=30, unique=True)
    description = models.TextField(blank=True)
    teacher = models.ForeignKey(settings.AUTH_USER_MODEL, on_delete=models.CASCADE, related_name='teaching_classes')
    created_at = models.DateTimeField(default=timezone.now)

    class Meta:
        ordering = ['-created_at']

    def __str__(self):
        return '%s(%s)' % (self.name, self.code)


class ClassMembership(models.Model):
    teaching_class = models.ForeignKey(TeachingClass, on_delete=models.CASCADE, related_name='memberships')
    student = models.ForeignKey(settings.AUTH_USER_MODEL, on_delete=models.CASCADE, related_name='class_memberships')
    joined_at = models.DateTimeField(default=timezone.now)

    class Meta:
        unique_together = ('teaching_class', 'student')
        ordering = ['-joined_at']


class ScoringConfig(models.Model):
    teacher = models.OneToOneField(settings.AUTH_USER_MODEL, on_delete=models.CASCADE, related_name='scoring_config')
    semantic_enabled = models.BooleanField(default=True)
    max_similarity_weight = models.FloatField(default=52.0)
    average_similarity_weight = models.FloatField(default=22.0)
    risk_hit_weight = models.FloatField(default=4.5)
    semantic_hit_weight = models.FloatField(default=2.5)
    parse_failure_penalty = models.FloatField(default=12.0)
    short_text_penalty = models.FloatField(default=4.0)
    short_text_threshold = models.PositiveIntegerField(default=80)
    urgent_priority_score = models.FloatField(default=55.0)
    review_priority_score = models.FloatField(default=75.0)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        verbose_name = '评分配置'
        verbose_name_plural = '评分配置'

    def __str__(self):
        return '%s 的评分配置' % self.teacher.username


class CourseAnnouncement(models.Model):
    course = models.ForeignKey(Course, on_delete=models.CASCADE, related_name='announcements')
    title = models.CharField(max_length=120)
    content = models.TextField()
    created_by = models.ForeignKey(settings.AUTH_USER_MODEL, on_delete=models.CASCADE, related_name='course_announcements')
    created_at = models.DateTimeField(default=timezone.now)

    class Meta:
        ordering = ['-created_at']

    def __str__(self):
        return '%s - %s' % (self.course.name, self.title)


class Enrollment(models.Model):
    course = models.ForeignKey(Course, on_delete=models.CASCADE, related_name='enrollments')
    student = models.ForeignKey(settings.AUTH_USER_MODEL, on_delete=models.CASCADE, related_name='course_enrollments')
    joined_at = models.DateTimeField(default=timezone.now)

    class Meta:
        unique_together = ('course', 'student')
        ordering = ['-joined_at']


class Assignment(models.Model):
    course = models.ForeignKey(Course, on_delete=models.CASCADE, related_name='assignments')
    title = models.CharField(max_length=120)
    description = models.TextField(blank=True)
    expected_type = models.CharField(max_length=10, choices=ASSIGNMENT_TYPE_CHOICES, default='auto')
    similarity_threshold = models.FloatField(default=0.6)
    allow_late_submission = models.BooleanField(default=True)
    max_file_size_mb = models.PositiveIntegerField(default=10)
    check_notes = models.CharField(max_length=255, blank=True)
    due_at = models.DateTimeField(null=True, blank=True)
    created_at = models.DateTimeField(default=timezone.now)

    class Meta:
        ordering = ['-created_at']

    def __str__(self):
        return self.title


def submission_upload_to(instance, filename):
    return 'submissions/course_%s/assignment_%s/%s_%s' % (
        instance.assignment.course_id,
        instance.assignment_id,
        instance.student.username,
        filename,
    )


class Submission(models.Model):
    assignment = models.ForeignKey(Assignment, on_delete=models.CASCADE, related_name='submissions')
    student = models.ForeignKey(settings.AUTH_USER_MODEL, on_delete=models.CASCADE, related_name='submissions')
    file = models.FileField(upload_to=submission_upload_to)
    original_name = models.CharField(max_length=255)
    detected_type = models.CharField(max_length=10, choices=SUBMISSION_TYPE_CHOICES, default='unknown')
    parse_status = models.CharField(max_length=20, choices=PARSE_STATUS_CHOICES, default='parsed')
    extracted_text = models.TextField(blank=True)
    normalized_content = models.TextField(blank=True)
    parser_note = models.CharField(max_length=255, blank=True)
    word_count = models.PositiveIntegerField(default=0)
    token_count = models.PositiveIntegerField(default=0)
    simhash = models.CharField(max_length=64, blank=True)
    score = models.DecimalField(max_digits=5, decimal_places=2, null=True, blank=True)
    teacher_comment = models.TextField(blank=True)
    graded_at = models.DateTimeField(null=True, blank=True)
    graded_by = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        null=True,
        blank=True,
        on_delete=models.SET_NULL,
        related_name='graded_submissions'
    )
    integrity_score = models.FloatField(null=True, blank=True)
    integrity_level = models.CharField(max_length=20, choices=INTEGRITY_LEVEL_CHOICES, blank=True)
    integrity_note = models.TextField(blank=True)
    submitted_at = models.DateTimeField(default=timezone.now)

    class Meta:
        ordering = ['-submitted_at']
        unique_together = ('assignment', 'student')

    def __str__(self):
        return '%s - %s' % (self.assignment.title, self.student.username)


class CheckTask(models.Model):
    assignment = models.ForeignKey(Assignment, on_delete=models.CASCADE, related_name='check_tasks')
    created_by = models.ForeignKey(settings.AUTH_USER_MODEL, on_delete=models.CASCADE, related_name='created_check_tasks')
    status = models.CharField(max_length=20, choices=TASK_STATUS_CHOICES, default='pending')
    algorithm_summary = models.CharField(max_length=255, default='SimHash 粗筛 + 文本/代码专用精查')
    submission_count = models.PositiveIntegerField(default=0)
    suspicious_pairs_count = models.PositiveIntegerField(default=0)
    highest_similarity = models.FloatField(default=0.0)
    average_similarity = models.FloatField(default=0.0)
    summary = models.TextField(blank=True)
    started_at = models.DateTimeField(null=True, blank=True)
    finished_at = models.DateTimeField(null=True, blank=True)
    created_at = models.DateTimeField(default=timezone.now)

    class Meta:
        ordering = ['-created_at']

    def __str__(self):
        return '任务 #%s - %s' % (self.id, self.assignment.title)


class ComparisonResult(models.Model):
    assignment = models.ForeignKey(Assignment, on_delete=models.CASCADE, related_name='comparison_results')
    task = models.ForeignKey(CheckTask, on_delete=models.CASCADE, related_name='results', null=True, blank=True)
    left_submission = models.ForeignKey(Submission, on_delete=models.CASCADE, related_name='left_results')
    right_submission = models.ForeignKey(Submission, on_delete=models.CASCADE, related_name='right_results')
    algorithm = models.CharField(max_length=80)
    similarity = models.FloatField(default=0.0)
    quick_similarity = models.FloatField(default=0.0)
    risk_level = models.CharField(max_length=20, choices=RISK_LEVEL_CHOICES, default='low')
    matched_length = models.PositiveIntegerField(default=0)
    highlight_left = models.TextField(blank=True)
    highlight_right = models.TextField(blank=True)
    detail = models.TextField(blank=True)
    reviewed_at = models.DateTimeField(null=True, blank=True)
    reviewed_by = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        null=True,
        blank=True,
        on_delete=models.SET_NULL,
        related_name='reviewed_comparison_results'
    )
    created_at = models.DateTimeField(default=timezone.now)

    class Meta:
        ordering = ['-similarity', '-created_at']
        unique_together = ('task', 'left_submission', 'right_submission')

    def __str__(self):
        return '%s: %.2f%%' % (self.assignment.title, self.similarity * 100)
