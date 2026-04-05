from django.contrib import admin

from checker.models import Assignment, CheckTask, ComparisonResult, Course, Enrollment, Submission, UserProfile


@admin.register(UserProfile)
class UserProfileAdmin(admin.ModelAdmin):
    list_display = ('user', 'role')


@admin.register(Course)
class CourseAdmin(admin.ModelAdmin):
    list_display = ('name', 'code', 'semester', 'status', 'teacher', 'created_at')
    search_fields = ('name', 'code', 'teacher__username')
    list_filter = ('status', 'semester')


@admin.register(Enrollment)
class EnrollmentAdmin(admin.ModelAdmin):
    list_display = ('course', 'student', 'joined_at')


@admin.register(Assignment)
class AssignmentAdmin(admin.ModelAdmin):
    list_display = ('title', 'course', 'expected_type', 'similarity_threshold', 'due_at', 'created_at')
    list_filter = ('expected_type', 'allow_late_submission')


@admin.register(Submission)
class SubmissionAdmin(admin.ModelAdmin):
    list_display = (
        'assignment',
        'student',
        'detected_type',
        'parse_status',
        'word_count',
        'token_count',
        'submitted_at',
    )
    search_fields = ('assignment__title', 'student__username', 'original_name')
    list_filter = ('detected_type', 'parse_status')


@admin.register(CheckTask)
class CheckTaskAdmin(admin.ModelAdmin):
    list_display = (
        'id',
        'assignment',
        'status',
        'submission_count',
        'suspicious_pairs_count',
        'highest_similarity',
        'created_at',
    )
    list_filter = ('status',)


@admin.register(ComparisonResult)
class ComparisonResultAdmin(admin.ModelAdmin):
    list_display = (
        'assignment',
        'task',
        'left_submission',
        'right_submission',
        'risk_level',
        'similarity',
        'quick_similarity',
        'created_at',
    )
    list_filter = ('risk_level', 'algorithm')
