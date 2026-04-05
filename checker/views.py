from collections import defaultdict

from django.contrib import messages
from django.contrib.auth import login
from django.contrib.auth.decorators import login_required
from django.db.models import Avg, Count, Max, Q
from django.http import HttpResponse
from django.shortcuts import get_object_or_404, redirect, render
from django.utils import timezone

from checker.forms import (
    AddClassMemberForm,
    AddClassCourseForm,
    AssignmentForm,
    CourseAnnouncementForm,
    CourseForm,
    JoinCourseForm,
    ManageClassCourseForm,
    RegisterForm,
    ScoringConfigForm,
    SubmissionForm,
    SubmissionGradeForm,
    TeachingClassForm,
    UserManageForm,
)
from checker.models import (
    Assignment,
    CheckTask,
    ClassMembership,
    ComparisonResult,
    Course,
    CourseAnnouncement,
    Enrollment,
    ScoringConfig,
    Submission,
    TeachingClass,
)
from checker.services import (
    build_relationship_graph,
    build_report_analysis,
    build_task_analysis,
    compute_submission_integrity_scores,
    detect_submission_type,
    export_bulk_reports_zip,
    export_result_report_excel,
    export_result_report_pdf,
    export_result_report_text,
    export_task_report_excel,
    export_task_report_pdf,
    export_task_report_text,
    get_scoring_config,
    get_semantic_status,
    parse_uploaded_file,
)
from checker.task_queue import enqueue_check_task


def register(request):
    if request.user.is_authenticated:
        return redirect('dashboard')
    form = RegisterForm(request.POST or None)
    if request.method == 'POST' and form.is_valid():
        user = form.save()
        login(request, user)
        messages.success(request, '注册成功，欢迎进入作业查重系统。')
        return redirect('dashboard')
    return render(request, 'checker/register.html', {'form': form})


def _user_role(user):
    return user.profile.role


def _teacher_required(request):
    if _user_role(request.user) != 'teacher':
        messages.error(request, '当前功能仅教师可用。')
        return False
    return True


def _student_required(request):
    if _user_role(request.user) != 'student':
        messages.error(request, '当前功能仅学生可用。')
        return False
    return True


def _teacher_courses(user):
    return Course.objects.filter(teacher=user).select_related('teaching_class').annotate(
        assignment_total=Count('assignments', distinct=True),
        student_total=Count('enrollments', distinct=True),
    )


def _student_courses(user):
    return Course.objects.filter(enrollments__student=user).distinct().select_related('teacher', 'teaching_class').annotate(
        assignment_total=Count('assignments', distinct=True),
    )


def _discoverable_courses(user):
    return Course.objects.filter(status='active').exclude(enrollments__student=user).select_related(
        'teacher', 'teaching_class'
    ).annotate(
        assignment_total=Count('assignments', distinct=True),
        student_total=Count('enrollments', distinct=True),
    )


def _teacher_classes(user):
    return TeachingClass.objects.filter(teacher=user).annotate(
        student_total=Count('memberships', distinct=True),
        course_total=Count('courses', distinct=True),
    )


def _teacher_students(user):
    from django.contrib.auth.models import User

    return User.objects.select_related('profile').filter(profile__role='student').order_by('username')


def _semantic_status_for_user(user):
    return get_semantic_status(user if _user_role(user) == 'teacher' else None)


def _ensure_integrity_scores_for_results(results, scoring_config=None):
    result_items = list(results)
    submission_ids = set()
    for item in result_items:
        if item.left_submission.integrity_score is None:
            submission_ids.add(item.left_submission_id)
        if item.right_submission.integrity_score is None:
            submission_ids.add(item.right_submission_id)
    if not submission_ids:
        return result_items

    submissions = list(
        Submission.objects.filter(id__in=submission_ids).select_related('assignment__course__teacher', 'student')
    )
    related_results = list(
        ComparisonResult.objects.filter(
            Q(left_submission_id__in=submission_ids) | Q(right_submission_id__in=submission_ids)
        ).select_related('assignment__course__teacher', 'left_submission', 'right_submission')
    )
    snapshots = compute_submission_integrity_scores(related_results, submissions, config=scoring_config)
    for submission in submissions:
        snapshot = snapshots.get(submission.id)
        if not snapshot:
            continue
        submission.integrity_score = snapshot['score']
        submission.integrity_level = snapshot['level']
        submission.integrity_note = snapshot['note']
        submission.save(update_fields=['integrity_score', 'integrity_level', 'integrity_note'])

    refreshed = {
        submission.id: submission
        for submission in Submission.objects.filter(id__in=submission_ids)
    }
    for item in result_items:
        if item.left_submission_id in refreshed:
            item.left_submission = refreshed[item.left_submission_id]
        if item.right_submission_id in refreshed:
            item.right_submission = refreshed[item.right_submission_id]
    return result_items


def _decorate_result_priority(result, scoring_config):
    scores = [score for score in [result.left_submission.integrity_score, result.right_submission.integrity_score] if score is not None]
    if not scores or not scoring_config:
        result.review_priority_level = 'pending'
        result.review_priority_label = '待评估'
        return result
    pair_score = min(scores)
    if pair_score <= scoring_config.urgent_priority_score:
        result.review_priority_level = 'high'
        result.review_priority_label = '高优先级'
    elif pair_score <= scoring_config.review_priority_score:
        result.review_priority_level = 'medium'
        result.review_priority_label = '中优先级'
    else:
        result.review_priority_level = 'low'
        result.review_priority_label = '常规复核'
    return result


def user_queryset():
    from django.contrib.auth.models import User
    return User.objects.select_related('profile').all().order_by('id')


def assignment_queryset_for_user(user):
    if _user_role(user) == 'teacher':
        return Assignment.objects.filter(course__teacher=user).select_related('course').annotate(
            submission_total=Count('submissions', distinct=True),
            task_total=Count('check_tasks', distinct=True),
        )
    return Assignment.objects.filter(course__enrollments__student=user).distinct().select_related('course').annotate(
        submission_total=Count('submissions', distinct=True),
        task_total=Count('check_tasks', distinct=True),
    )


def submission_queryset_for_user(user):
    if _user_role(user) == 'teacher':
        return Submission.objects.filter(assignment__course__teacher=user).select_related(
            'assignment', 'student', 'assignment__course', 'graded_by'
        )
    return Submission.objects.filter(student=user).select_related('assignment', 'assignment__course', 'graded_by')


def task_queryset_for_user(user):
    if _user_role(user) == 'teacher':
        return CheckTask.objects.filter(assignment__course__teacher=user).select_related('assignment', 'assignment__course')
    return CheckTask.objects.filter(assignment__course__enrollments__student=user).distinct().select_related(
        'assignment', 'assignment__course'
    )


def result_queryset_for_user(user):
    if _user_role(user) == 'teacher':
        return ComparisonResult.objects.filter(assignment__course__teacher=user).select_related(
            'assignment', 'left_submission__student', 'right_submission__student', 'task'
        )
    return ComparisonResult.objects.filter(
        Q(left_submission__student=user) | Q(right_submission__student=user)
    ).select_related('assignment', 'left_submission__student', 'right_submission__student', 'task')


def _dashboard_capability_cards(user=None):
    semantic_status = _semantic_status_for_user(user) if user is not None else get_semantic_status()
    return [
        {
            'title': '多模态接入',
            'summary': '覆盖文本报告、简答题和代码作业，支持 txt/docx/pdf 与主流代码文件上传。',
            'meta': '对应任务书中的多类型作业支持要求',
        },
        {
            'title': '算法调度',
            'summary': '文本默认执行 SimHash + TF-IDF，代码执行 SimHash + Tokenization + LCS，并按文件类型自动调度。',
            'meta': '支持批量任务粗筛与精查分流',
        },
        {
            'title': '深度语义增强',
            'summary': '已预留深度语义编码链路，用于识别改写型抄袭。当前状态：%s' % (
                '已启用' if semantic_status['enabled'] else '环境未就绪，自动降级'
            ),
            'meta': semantic_status['message'],
        },
        {
            'title': '智能报告',
            'summary': '报告支持逐项可疑分析、段落级证据、风险建议和任务级汇总导出。',
            'meta': '重点强化双栏对照与教师复核体验',
        },
    ]


def _analytics_labels():
    return {
        'risk': {'high': '高风险', 'medium': '中风险', 'low': '低风险'},
        'parse': {'parsed': '解析成功', 'partial': '部分解析', 'failed': '解析失败'},
        'type': {'text': '文本', 'code': '代码', 'unknown': '未知'},
    }


@login_required
def dashboard(request):
    role = _user_role(request.user)
    courses = _teacher_courses(request.user) if role == 'teacher' else _student_courses(request.user)
    discoverable_courses = _discoverable_courses(request.user)[:4] if role == 'student' else Course.objects.none()
    assignments = assignment_queryset_for_user(request.user)[:6]
    recent_tasks = task_queryset_for_user(request.user)[:5]
    semantic_status = _semantic_status_for_user(request.user)

    stats = {
        'course_total': courses.count(),
        'assignment_total': assignment_queryset_for_user(request.user).count(),
        'submission_total': submission_queryset_for_user(request.user).count(),
        'result_total': result_queryset_for_user(request.user).count(),
    }

    return render(
        request,
        'checker/dashboard.html',
        {
            'role': role,
            'courses': courses[:5],
            'discoverable_courses': discoverable_courses,
            'assignments': assignments,
            'recent_tasks': recent_tasks,
            'stats': stats,
            'join_form': JoinCourseForm() if role == 'student' else None,
            'semantic_status': semantic_status,
            'capability_cards': _dashboard_capability_cards(request.user),
        },
    )


@login_required
def course_list(request):
    role = _user_role(request.user)
    courses = _teacher_courses(request.user) if role == 'teacher' else _student_courses(request.user)
    discoverable_courses = _discoverable_courses(request.user) if role == 'student' else Course.objects.none()
    return render(
        request,
        'checker/course_list.html',
        {'courses': courses, 'discoverable_courses': discoverable_courses, 'role': role},
    )


@login_required
def course_create(request):
    if not _teacher_required(request):
        return redirect('dashboard')
    initial = {}
    class_id = request.GET.get('class_id')
    if class_id and class_id.isdigit():
        try:
            initial['teaching_class'] = TeachingClass.objects.get(id=int(class_id), teacher=request.user)
        except TeachingClass.DoesNotExist:
            pass
    form = CourseForm(request.POST or None, teacher=request.user, initial=initial)
    if request.method == 'POST' and form.is_valid():
        course = form.save(commit=False)
        course.teacher = request.user
        course.save()
        messages.success(request, '课程创建成功。')
        return redirect('course_detail', course_id=course.id)
    return render(request, 'checker/form.html', {'title': '创建课程', 'form': form})


@login_required
def course_edit(request, course_id):
    if not _teacher_required(request):
        return redirect('dashboard')
    course = get_object_or_404(Course, id=course_id, teacher=request.user)
    form = CourseForm(request.POST or None, instance=course, teacher=request.user)
    if request.method == 'POST' and form.is_valid():
        form.save()
        messages.success(request, '课程信息已更新。')
        return redirect('course_detail', course_id=course.id)
    return render(request, 'checker/form.html', {'title': '编辑课程', 'form': form})


@login_required
def course_delete(request, course_id):
    if not _teacher_required(request):
        return redirect('dashboard')
    course = get_object_or_404(Course, id=course_id, teacher=request.user)
    if request.method == 'POST':
        course.delete()
        messages.success(request, '课程已删除。')
        return redirect('course_list')
    return render(request, 'checker/confirm_delete.html', {'title': '删除课程', 'object_name': course.name})


@login_required
def announcement_create(request, course_id):
    if not _teacher_required(request):
        return redirect('dashboard')
    course = get_object_or_404(Course, id=course_id, teacher=request.user)
    form = CourseAnnouncementForm(request.POST or None)
    if request.method == 'POST' and form.is_valid():
        announcement = form.save(commit=False)
        announcement.course = course
        announcement.created_by = request.user
        announcement.save()
        messages.success(request, '课程公告已发布。')
        return redirect('course_detail', course_id=course.id)
    return render(request, 'checker/form.html', {'title': '发布课程公告', 'form': form, 'course': course})


@login_required
def announcement_delete(request, announcement_id):
    if not _teacher_required(request):
        return redirect('dashboard')
    announcement = get_object_or_404(CourseAnnouncement.objects.select_related('course'), id=announcement_id, course__teacher=request.user)
    if request.method == 'POST':
        course_id = announcement.course_id
        announcement.delete()
        messages.success(request, '课程公告已删除。')
        return redirect('course_detail', course_id=course_id)
    return render(request, 'checker/confirm_delete.html', {'title': '删除公告', 'object_name': announcement.title})


@login_required
def class_list(request):
    if not _teacher_required(request):
        return redirect('dashboard')
    classes = _teacher_classes(request.user)
    return render(request, 'checker/class_list.html', {'classes': classes})


@login_required
def class_create(request):
    if not _teacher_required(request):
        return redirect('dashboard')
    form = TeachingClassForm(request.POST or None)
    if request.method == 'POST' and form.is_valid():
        teaching_class = form.save(commit=False)
        teaching_class.teacher = request.user
        teaching_class.save()
        messages.success(request, '班级已创建。')
        return redirect('class_detail', class_id=teaching_class.id)
    return render(request, 'checker/form.html', {'title': '创建班级', 'form': form})


@login_required
def class_edit(request, class_id):
    if not _teacher_required(request):
        return redirect('dashboard')
    teaching_class = get_object_or_404(TeachingClass, id=class_id, teacher=request.user)
    form = TeachingClassForm(request.POST or None, instance=teaching_class)
    if request.method == 'POST' and form.is_valid():
        form.save()
        messages.success(request, '班级信息已更新。')
        return redirect('class_detail', class_id=teaching_class.id)
    return render(request, 'checker/form.html', {'title': '编辑班级', 'form': form})


@login_required
def class_delete(request, class_id):
    if not _teacher_required(request):
        return redirect('dashboard')
    teaching_class = get_object_or_404(TeachingClass, id=class_id, teacher=request.user)
    if request.method == 'POST':
        teaching_class.delete()
        messages.success(request, '班级已删除。')
        return redirect('class_list')
    return render(request, 'checker/confirm_delete.html', {'title': '删除班级', 'object_name': teaching_class.name})


@login_required
def class_detail(request, class_id):
    if not _teacher_required(request):
        return redirect('dashboard')
    teaching_class = get_object_or_404(TeachingClass.objects.select_related('teacher'), id=class_id, teacher=request.user)
    memberships = teaching_class.memberships.select_related('student')
    courses = teaching_class.courses.annotate(
        assignment_total=Count('assignments', distinct=True),
        student_total=Count('enrollments', distinct=True),
    )
    student_ids = list(memberships.values_list('student_id', flat=True))
    results = ComparisonResult.objects.filter(
        assignment__course__teaching_class=teaching_class,
        left_submission__student_id__in=student_ids,
        right_submission__student_id__in=student_ids,
    ).select_related('left_submission__student', 'right_submission__student', 'assignment')
    submissions = Submission.objects.filter(
        assignment__course__teaching_class=teaching_class,
        student_id__in=student_ids,
    ).select_related('student', 'assignment')
    assignments_total = Assignment.objects.filter(course__teaching_class=teaching_class).count()
    graph = build_relationship_graph(results, limit=32)
    risk_counts = {'high': 0, 'medium': 0, 'low': 0}
    risk_weights = defaultdict(float)
    for item in results:
        risk_counts[item.risk_level] += 1
        weight = {'high': 3.0, 'medium': 2.0, 'low': 1.0}[item.risk_level]
        risk_weights[item.left_submission.student.username] += weight
        risk_weights[item.right_submission.student.username] += weight
    flagged_students = [
        {'name': name, 'score': score}
        for name, score in sorted(risk_weights.items(), key=lambda pair: pair[1], reverse=True)[:8]
    ]
    integrity_snapshots = compute_submission_integrity_scores(list(results), list(submissions))
    integrity_by_student = defaultdict(list)
    for submission in submissions:
        snapshot = integrity_snapshots.get(submission.id)
        if snapshot:
            integrity_by_student[submission.student.username].append(snapshot['score'])
    integrity_ranking = [
        {
            'student': student,
            'score': round(sum(scores) / float(len(scores)), 2),
            'label': '需关注' if (sum(scores) / float(len(scores))) < 60 else '稳定',
        }
        for student, scores in integrity_by_student.items()
        if scores
    ]
    integrity_ranking.sort(key=lambda item: item['score'])
    class_metrics = {
        'student_total': memberships.count(),
        'course_total': courses.count(),
        'assignment_total': assignments_total,
        'result_total': results.count(),
        'high_risk_total': risk_counts['high'],
    }
    member_form = AddClassMemberForm(students=_teacher_students(request.user).exclude(class_memberships__teaching_class=teaching_class))
    course_form = AddClassCourseForm(courses=Course.objects.filter(teacher=request.user).exclude(teaching_class=teaching_class).order_by('-created_at'))
    manage_course_form = ManageClassCourseForm(
        courses=teaching_class.courses.order_by('-created_at'),
        target_classes=TeachingClass.objects.filter(teacher=request.user).exclude(id=teaching_class.id).order_by('-created_at'),
    )
    return render(
        request,
        'checker/class_detail.html',
        {
            'teaching_class': teaching_class,
            'memberships': memberships,
            'courses': courses,
            'member_form': member_form,
            'course_form': course_form,
            'manage_course_form': manage_course_form,
            'class_metrics': class_metrics,
            'risk_counts': risk_counts,
            'flagged_students': flagged_students,
            'integrity_ranking': integrity_ranking[:10],
            'relationship_nodes': graph['nodes'],
            'relationship_edges': graph['edges'],
        },
    )


@login_required
def class_add_student(request, class_id):
    if not _teacher_required(request):
        return redirect('dashboard')
    teaching_class = get_object_or_404(TeachingClass, id=class_id, teacher=request.user)
    form = AddClassMemberForm(request.POST or None, students=_teacher_students(request.user))
    if request.method == 'POST' and form.is_valid():
        students = form.cleaned_data['students']
        added = 0
        for student in students:
            _, created = ClassMembership.objects.get_or_create(teaching_class=teaching_class, student=student)
            if created:
                added += 1
        if added:
            messages.success(request, '已添加 %s 名学生到班级。' % added)
        else:
            messages.info(request, '所选学生已经都在当前班级中。')
    return redirect('class_detail', class_id=teaching_class.id)


@login_required
def class_add_course(request, class_id):
    if not _teacher_required(request):
        return redirect('dashboard')
    teaching_class = get_object_or_404(TeachingClass, id=class_id, teacher=request.user)
    form = AddClassCourseForm(
        request.POST or None,
        courses=Course.objects.filter(teacher=request.user).exclude(teaching_class=teaching_class).order_by('-created_at'),
    )
    if request.method == 'POST' and form.is_valid():
        courses = form.cleaned_data['courses']
        updated = courses.update(teaching_class=teaching_class)
        messages.success(request, '已关联 %s 门课程到班级。' % updated)
    return redirect('class_detail', class_id=teaching_class.id)


@login_required
def class_manage_courses(request, class_id):
    if not _teacher_required(request):
        return redirect('dashboard')
    teaching_class = get_object_or_404(TeachingClass, id=class_id, teacher=request.user)
    form = ManageClassCourseForm(
        request.POST or None,
        courses=teaching_class.courses.order_by('-created_at'),
        target_classes=TeachingClass.objects.filter(teacher=request.user).exclude(id=teaching_class.id).order_by('-created_at'),
    )
    if request.method == 'POST' and form.is_valid():
        courses = form.cleaned_data['courses']
        action = form.cleaned_data['action']
        if action == 'unbind':
            updated = courses.update(teaching_class=None)
            messages.success(request, '已解绑 %s 门课程。' % updated)
        else:
            target_class = form.cleaned_data['target_class']
            updated = courses.update(teaching_class=target_class)
            messages.success(request, '已将 %s 门课程重分配到班级：%s。' % (updated, target_class.name))
    return redirect('class_detail', class_id=teaching_class.id)


@login_required
def class_remove_student(request, class_id, membership_id):
    if not _teacher_required(request):
        return redirect('dashboard')
    membership = get_object_or_404(
        ClassMembership.objects.select_related('teaching_class'),
        id=membership_id,
        teaching_class_id=class_id,
        teaching_class__teacher=request.user,
    )
    if request.method == 'POST':
        membership.delete()
        messages.success(request, '学生已移出班级。')
        return redirect('class_detail', class_id=class_id)
    return render(request, 'checker/confirm_delete.html', {'title': '移出班级', 'object_name': membership.student.username})


@login_required
def course_join(request):
    if not _student_required(request):
        return redirect('dashboard')
    form = JoinCourseForm(request.POST or None)
    if request.method == 'POST' and form.is_valid():
        course = get_object_or_404(Course, code=form.cleaned_data['code'], status='active')
        Enrollment.objects.get_or_create(course=course, student=request.user)
        messages.success(request, '已加入课程：%s。' % course.name)
    return redirect('course_list')


@login_required
def course_join_direct(request, course_id):
    if not _student_required(request):
        return redirect('dashboard')
    course = get_object_or_404(Course, id=course_id, status='active')
    Enrollment.objects.get_or_create(course=course, student=request.user)
    messages.success(request, '已加入课程：%s。' % course.name)
    return redirect('course_detail', course_id=course.id)


@login_required
def course_detail(request, course_id):
    course = get_object_or_404(Course.objects.select_related('teacher', 'teaching_class'), id=course_id)
    role = _user_role(request.user)
    if role == 'teacher' and course.teacher != request.user:
        messages.error(request, '你无权查看该课程。')
        return redirect('dashboard')
    if role == 'student' and not Enrollment.objects.filter(course=course, student=request.user).exists():
        messages.error(request, '请先加入该课程。')
        return redirect('course_list')

    assignments = course.assignments.annotate(
        submission_total=Count('submissions', distinct=True),
        task_total=Count('check_tasks', distinct=True),
    )
    students = course.enrollments.select_related('student')
    announcements = course.announcements.select_related('created_by')[:8]
    class_member_total = course.teaching_class.memberships.count() if course.teaching_class_id else 0
    return render(
        request,
        'checker/course_detail.html',
        {
            'course': course,
            'assignments': assignments,
            'students': students,
            'announcements': announcements,
            'role': role,
            'class_member_total': class_member_total,
        },
    )


@login_required
def course_sync_class_members(request, course_id):
    if not _teacher_required(request):
        return redirect('dashboard')
    course = get_object_or_404(Course.objects.select_related('teaching_class'), id=course_id, teacher=request.user)
    if not course.teaching_class_id:
        messages.error(request, '该课程尚未绑定班级，无法执行同步。')
        return redirect('course_detail', course_id=course.id)
    added = 0
    for membership in course.teaching_class.memberships.select_related('student'):
        _, created = Enrollment.objects.get_or_create(course=course, student=membership.student)
        if created:
            added += 1
    messages.success(request, '已从班级同步 %s 名学生到课程。' % added)
    return redirect('course_detail', course_id=course.id)


@login_required
def assignment_list(request):
    assignments = assignment_queryset_for_user(request.user)
    return render(request, 'checker/assignment_list.html', {'assignments': assignments, 'role': _user_role(request.user)})


@login_required
def assignment_create(request, course_id):
    if not _teacher_required(request):
        return redirect('dashboard')
    course = get_object_or_404(Course, id=course_id, teacher=request.user)
    form = AssignmentForm(request.POST or None)
    if request.method == 'POST' and form.is_valid():
        assignment = form.save(commit=False)
        assignment.course = course
        assignment.save()
        messages.success(request, '作业已发布。')
        return redirect('assignment_detail', assignment_id=assignment.id)
    return render(request, 'checker/form.html', {'title': '发布作业', 'form': form, 'course': course})


@login_required
def assignment_edit(request, assignment_id):
    if not _teacher_required(request):
        return redirect('dashboard')
    assignment = get_object_or_404(Assignment.objects.select_related('course'), id=assignment_id, course__teacher=request.user)
    form = AssignmentForm(request.POST or None, instance=assignment)
    if request.method == 'POST' and form.is_valid():
        form.save()
        messages.success(request, '作业信息已更新。')
        return redirect('assignment_detail', assignment_id=assignment.id)
    return render(request, 'checker/form.html', {'title': '编辑作业', 'form': form, 'assignment': assignment})


@login_required
def assignment_delete(request, assignment_id):
    if not _teacher_required(request):
        return redirect('dashboard')
    assignment = get_object_or_404(Assignment.objects.select_related('course'), id=assignment_id, course__teacher=request.user)
    if request.method == 'POST':
        course_id = assignment.course_id
        assignment.delete()
        messages.success(request, '作业已删除。')
        return redirect('course_detail', course_id=course_id)
    return render(request, 'checker/confirm_delete.html', {'title': '删除作业', 'object_name': assignment.title})


@login_required
def assignment_detail(request, assignment_id):
    assignment = get_object_or_404(Assignment.objects.select_related('course', 'course__teacher'), id=assignment_id)
    role = _user_role(request.user)
    if role == 'teacher' and assignment.course.teacher != request.user:
        messages.error(request, '你无权查看该作业。')
        return redirect('dashboard')
    if role == 'student' and not Enrollment.objects.filter(course=assignment.course, student=request.user).exists():
        messages.error(request, '你尚未加入该课程。')
        return redirect('course_list')

    submission = Submission.objects.filter(assignment=assignment, student=request.user).first() if role == 'student' else None
    submissions = assignment.submissions.select_related('student', 'graded_by')
    tasks = assignment.check_tasks.all()
    results = assignment.comparison_results.select_related('left_submission__student', 'right_submission__student', 'task')[:8]

    return render(
        request,
        'checker/assignment_detail.html',
        {
            'assignment': assignment,
            'role': role,
            'submission': submission,
            'submissions': submissions,
            'tasks': tasks,
            'results': results,
        },
    )


@login_required
def submission_grade(request, submission_id):
    if not _teacher_required(request):
        return redirect('dashboard')
    submission = get_object_or_404(
        Submission.objects.select_related('assignment', 'assignment__course'),
        id=submission_id,
        assignment__course__teacher=request.user,
    )
    form = SubmissionGradeForm(request.POST or None, instance=submission)
    if request.method == 'POST' and form.is_valid():
        graded = form.save(commit=False)
        graded.graded_at = timezone.now()
        graded.graded_by = request.user
        graded.save()
        messages.success(request, '作业评分与评语已保存。')
        return redirect('assignment_detail', assignment_id=submission.assignment_id)
    return render(request, 'checker/form.html', {'title': '作业评分与评语', 'form': form, 'submission': submission})


@login_required
def submission_list(request):
    submissions = submission_queryset_for_user(request.user)
    return render(request, 'checker/submission_list.html', {'submissions': submissions, 'role': _user_role(request.user)})


@login_required
def submission_create(request, assignment_id):
    assignment = get_object_or_404(Assignment.objects.select_related('course'), id=assignment_id)
    if not _student_required(request):
        return redirect('assignment_detail', assignment_id=assignment.id)
    if not Enrollment.objects.filter(course=assignment.course, student=request.user).exists():
        messages.error(request, '你尚未加入该课程。')
        return redirect('course_list')
    if assignment.due_at and assignment.due_at < timezone.now() and not assignment.allow_late_submission:
        messages.error(request, '该作业已截止，当前不允许补交。')
        return redirect('assignment_detail', assignment_id=assignment.id)

    instance = Submission.objects.filter(assignment=assignment, student=request.user).first()
    form = SubmissionForm(request.POST or None, request.FILES or None, instance=instance, assignment=assignment)
    if request.method == 'POST' and form.is_valid():
        submission = form.save(commit=False)
        submission.assignment = assignment
        submission.student = request.user
        submission.original_name = request.FILES['file'].name
        submission.detected_type = detect_submission_type(submission.original_name, assignment.expected_type)
        parsed = parse_uploaded_file(request.FILES['file'], submission.detected_type)
        submission.extracted_text = parsed['raw_text']
        submission.normalized_content = parsed['normalized']
        submission.parser_note = parsed['note']
        submission.parse_status = parsed['status']
        submission.word_count = parsed['word_count']
        submission.token_count = parsed['token_count']
        submission.simhash = parsed['simhash']
        submission.save()
        messages.success(request, '作业提交成功。')
        if submission.parser_note:
            messages.warning(request, submission.parser_note)
        return redirect('assignment_detail', assignment_id=assignment.id)
    return render(request, 'checker/form.html', {'title': '提交作业', 'form': form, 'assignment': assignment})


@login_required
def check_task_list(request):
    tasks = task_queryset_for_user(request.user)
    status = request.GET.get('status', '').strip()
    keyword = request.GET.get('q', '').strip()
    if status:
        tasks = tasks.filter(status=status)
    if keyword:
        task_query = Q(assignment__title__icontains=keyword) | Q(assignment__course__name__icontains=keyword)
        if keyword.isdigit():
            task_query |= Q(id=int(keyword))
        tasks = tasks.filter(task_query)
    return render(
        request,
        'checker/check_task_list.html',
        {'tasks': tasks, 'role': _user_role(request.user), 'selected_status': status, 'keyword': keyword},
    )


@login_required
def run_check(request, assignment_id):
    if not _teacher_required(request):
        return redirect('dashboard')
    assignment = get_object_or_404(
        Assignment.objects.select_related('course', 'course__teacher'),
        id=assignment_id,
        course__teacher=request.user,
    )
    submissions = [item for item in assignment.submissions.select_related('student') if item.normalized_content]
    if len(submissions) < 2:
        messages.error(request, '至少需要两份有效提交才能开始查重。')
        return redirect('assignment_detail', assignment_id=assignment.id)

    task = CheckTask.objects.create(
        assignment=assignment,
        created_by=request.user,
        status='pending',
        submission_count=len(submissions),
        summary='任务已加入异步队列，等待后台执行。',
    )
    enqueue_check_task(task.id)
    messages.success(request, '查重任务已加入异步队列，系统会在后台完成批量比对。')
    return redirect('check_task_detail', task_id=task.id)


@login_required
def check_task_detail(request, task_id):
    task = get_object_or_404(CheckTask.objects.select_related('assignment', 'assignment__course'), id=task_id)
    if _user_role(request.user) == 'teacher' and task.assignment.course.teacher != request.user:
        messages.error(request, '你无权查看该任务。')
        return redirect('dashboard')
    if _user_role(request.user) == 'student' and not Enrollment.objects.filter(course=task.assignment.course, student=request.user).exists():
        messages.error(request, '你无权查看该任务。')
        return redirect('dashboard')
    results = task.results.select_related('left_submission__student', 'right_submission__student')
    task_analysis = build_task_analysis(task, results)
    return render(
        request,
        'checker/check_task_detail.html',
        {
            'task': task,
            'results': results,
            'result_count': results.count(),
            'task_analysis': task_analysis,
            'semantic_status': _semantic_status_for_user(request.user),
        },
    )


@login_required
def export_task_report(request, task_id):
    task = get_object_or_404(CheckTask.objects.select_related('assignment', 'assignment__course'), id=task_id)
    if _user_role(request.user) == 'teacher' and task.assignment.course.teacher != request.user:
        messages.error(request, '你无权导出该任务报告。')
        return redirect('dashboard')
    results = task.results.select_related('left_submission__student', 'right_submission__student')
    content = export_task_report_text(task, results)
    response = HttpResponse(content, content_type='text/plain; charset=utf-8')
    response['Content-Disposition'] = 'attachment; filename="task_report_%s.txt"' % task.id
    return response


@login_required
def export_task_report_pdf_view(request, task_id):
    task = get_object_or_404(CheckTask.objects.select_related('assignment', 'assignment__course'), id=task_id)
    if _user_role(request.user) == 'teacher' and task.assignment.course.teacher != request.user:
        messages.error(request, '你无权导出该任务报告。')
        return redirect('dashboard')
    results = task.results.select_related('left_submission__student', 'right_submission__student')
    content = export_task_report_pdf(task, results)
    response = HttpResponse(content, content_type='application/pdf')
    response['Content-Disposition'] = 'attachment; filename="task_report_%s.pdf"' % task.id
    return response


@login_required
def export_task_report_excel_view(request, task_id):
    task = get_object_or_404(CheckTask.objects.select_related('assignment', 'assignment__course'), id=task_id)
    if _user_role(request.user) == 'teacher' and task.assignment.course.teacher != request.user:
        messages.error(request, '你无权导出该任务报告。')
        return redirect('dashboard')
    results = task.results.select_related('left_submission__student', 'right_submission__student')
    content = export_task_report_excel(task, results)
    response = HttpResponse(content, content_type='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet')
    response['Content-Disposition'] = 'attachment; filename="task_report_%s.xlsx"' % task.id
    return response


@login_required
def report_list(request):
    results = result_queryset_for_user(request.user)
    teacher_classes = _teacher_classes(request.user) if _user_role(request.user) == 'teacher' else TeachingClass.objects.none()
    scoring_config = get_scoring_config(request.user) if _user_role(request.user) == 'teacher' else None
    if scoring_config:
        _ensure_integrity_scores_for_results(
            results.select_related('assignment__course__teacher', 'left_submission', 'right_submission'),
            scoring_config=scoring_config,
        )
        results = result_queryset_for_user(request.user)
    class_id = request.GET.get('class_id', '').strip()
    priority = request.GET.get('priority', '').strip()
    reviewed = request.GET.get('reviewed', '').strip()
    risk = request.GET.get('risk', '').strip()
    keyword = request.GET.get('q', '').strip()
    semantic_only = request.GET.get('semantic') == '1'
    if class_id and class_id.isdigit():
        results = results.filter(assignment__course__teaching_class_id=int(class_id))
    if risk:
        results = results.filter(risk_level=risk)
    if keyword:
        results = results.filter(
            Q(assignment__title__icontains=keyword) |
            Q(left_submission__student__username__icontains=keyword) |
            Q(right_submission__student__username__icontains=keyword)
        )
    if semantic_only:
        results = results.filter(algorithm__icontains='深度语义编码')
    if reviewed == '1':
        results = results.filter(reviewed_at__isnull=False)
    elif reviewed == '0':
        results = results.filter(reviewed_at__isnull=True)
    if priority and scoring_config:
        urgent = scoring_config.urgent_priority_score
        review = scoring_config.review_priority_score
        if priority == 'high':
            results = results.filter(Q(left_submission__integrity_score__lte=urgent) | Q(right_submission__integrity_score__lte=urgent))
        elif priority == 'medium':
            high_q = Q(left_submission__integrity_score__lte=urgent) | Q(right_submission__integrity_score__lte=urgent)
            medium_q = Q(left_submission__integrity_score__lte=review) | Q(right_submission__integrity_score__lte=review)
            results = results.filter(medium_q).exclude(high_q)
        elif priority == 'low':
            results = results.filter(
                Q(left_submission__integrity_score__gt=review) | Q(left_submission__integrity_score__isnull=True),
                Q(right_submission__integrity_score__gt=review) | Q(right_submission__integrity_score__isnull=True),
            )
    results = results.select_related(
        'assignment',
        'assignment__course',
        'assignment__course__teaching_class',
        'left_submission__student',
        'right_submission__student',
        'reviewed_by',
    )
    if request.method == 'POST':
        if not _teacher_required(request):
            return redirect('report_list')
        selected_ids = [int(item) for item in request.POST.getlist('selected_reports') if item.isdigit()]
        action = request.POST.get('bulk_action', '').strip()
        selected_results = results.filter(id__in=selected_ids)
        if not selected_ids or not selected_results.exists():
            messages.warning(request, '请先勾选要操作的报告。')
            return redirect('report_list')
        if action == 'delete':
            count = selected_results.count()
            selected_results.delete()
            messages.success(request, '已批量删除 %s 份报告。' % count)
            return redirect('report_list')
        if action == 'reviewed':
            count = selected_results.update(reviewed_at=timezone.now(), reviewed_by=request.user)
            messages.success(request, '已批量标记 %s 份报告为已复核。' % count)
            return redirect('report_list')
        if action == 'export':
            content = export_bulk_reports_zip(list(selected_results))
            response = HttpResponse(content, content_type='application/zip')
            response['Content-Disposition'] = 'attachment; filename="reports_bundle.zip"'
            return response
        messages.warning(request, '未识别的批量操作。')
        return redirect('report_list')
    result_items = list(results)
    if scoring_config:
        for item in result_items:
            _decorate_result_priority(item, scoring_config)
    return render(
        request,
        'checker/report_list.html',
        {
            'results': result_items,
            'teacher_classes': teacher_classes,
            'scoring_config': scoring_config,
            'selected_class_id': class_id,
            'selected_priority': priority,
            'selected_reviewed': reviewed,
            'selected_risk': risk,
            'keyword': keyword,
            'semantic_only': semantic_only,
        },
    )


@login_required
def result_detail(request, result_id):
    result = get_object_or_404(
        ComparisonResult.objects.select_related(
            'assignment', 'assignment__course', 'left_submission__student', 'right_submission__student', 'task'
        ),
        id=result_id,
    )
    if _user_role(request.user) == 'teacher' and result.assignment.course.teacher != request.user:
        messages.error(request, '你无权查看该报告。')
        return redirect('dashboard')
    if _user_role(request.user) == 'student':
        user_ids = [result.left_submission.student_id, result.right_submission.student_id]
        if request.user.id not in user_ids:
            messages.error(request, '你无权查看该报告。')
            return redirect('dashboard')
    analysis = build_report_analysis(result)
    return render(
        request,
        'checker/result_detail.html',
        {'result': result, 'analysis': analysis, 'semantic_status': _semantic_status_for_user(request.user)},
    )


@login_required
def export_result_report(request, result_id):
    result = get_object_or_404(
        ComparisonResult.objects.select_related(
            'assignment', 'assignment__course', 'left_submission__student', 'right_submission__student', 'task'
        ),
        id=result_id,
    )
    if _user_role(request.user) == 'teacher' and result.assignment.course.teacher != request.user:
        messages.error(request, '你无权导出该报告。')
        return redirect('dashboard')
    analysis = build_report_analysis(result)
    content = export_result_report_text(result, analysis)
    response = HttpResponse(content, content_type='text/plain; charset=utf-8')
    response['Content-Disposition'] = 'attachment; filename="comparison_report_%s.txt"' % result.id
    return response


@login_required
def export_result_report_pdf_view(request, result_id):
    result = get_object_or_404(
        ComparisonResult.objects.select_related(
            'assignment', 'assignment__course', 'left_submission__student', 'right_submission__student', 'task'
        ),
        id=result_id,
    )
    if _user_role(request.user) == 'teacher' and result.assignment.course.teacher != request.user:
        messages.error(request, '你无权导出该报告。')
        return redirect('dashboard')
    analysis = build_report_analysis(result)
    content = export_result_report_pdf(result, analysis)
    response = HttpResponse(content, content_type='application/pdf')
    response['Content-Disposition'] = 'attachment; filename="comparison_report_%s.pdf"' % result.id
    return response


@login_required
def export_result_report_excel_view(request, result_id):
    result = get_object_or_404(
        ComparisonResult.objects.select_related(
            'assignment', 'assignment__course', 'left_submission__student', 'right_submission__student', 'task'
        ),
        id=result_id,
    )
    if _user_role(request.user) == 'teacher' and result.assignment.course.teacher != request.user:
        messages.error(request, '你无权导出该报告。')
        return redirect('dashboard')
    analysis = build_report_analysis(result)
    content = export_result_report_excel(result, analysis)
    response = HttpResponse(content, content_type='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet')
    response['Content-Disposition'] = 'attachment; filename="comparison_report_%s.xlsx"' % result.id
    return response


@login_required
def result_delete(request, result_id):
    if not _teacher_required(request):
        return redirect('dashboard')
    result = get_object_or_404(
        ComparisonResult.objects.select_related('assignment', 'assignment__course', 'task'),
        id=result_id,
        assignment__course__teacher=request.user,
    )
    if request.method == 'POST':
        target = result.task_id
        result.delete()
        messages.success(request, '查重报告已删除。')
        if target:
            return redirect('check_task_detail', task_id=target)
        return redirect('report_list')
    return render(request, 'checker/confirm_delete.html', {'title': '删除查重报告', 'object_name': '报告 #%s' % result.id})


@login_required
def analytics(request):
    assignments = assignment_queryset_for_user(request.user)
    tasks = task_queryset_for_user(request.user)
    results = result_queryset_for_user(request.user)
    submissions = submission_queryset_for_user(request.user)
    selected_course_id = request.GET.get('course_id', '').strip()
    selected_assignment_id = request.GET.get('assignment_id', '').strip()

    if selected_course_id and selected_course_id.isdigit():
        tasks = tasks.filter(assignment__course_id=int(selected_course_id))
        results = results.filter(assignment__course_id=int(selected_course_id))
        submissions = submissions.filter(assignment__course_id=int(selected_course_id))
        assignments = assignments.filter(course_id=int(selected_course_id))
    if selected_assignment_id and selected_assignment_id.isdigit():
        tasks = tasks.filter(assignment_id=int(selected_assignment_id))
        results = results.filter(assignment_id=int(selected_assignment_id))
        submissions = submissions.filter(assignment_id=int(selected_assignment_id))
        assignments = assignments.filter(id=int(selected_assignment_id))

    top_results = results.order_by('-similarity')[:10]
    summary = results.aggregate(avg_similarity=Avg('similarity'), max_similarity=Max('similarity'))
    type_breakdown = submissions.values('detected_type').annotate(total=Count('id')).order_by('-total')
    risk_breakdown = results.values('risk_level').annotate(total=Count('id')).order_by('-total')
    parse_breakdown = submissions.values('parse_status').annotate(total=Count('id')).order_by('-total')
    algorithm_breakdown = results.values('algorithm').annotate(total=Count('id')).order_by('-total')
    labels = _analytics_labels()

    type_chart = [{'label': labels['type'].get(item['detected_type'], item['detected_type']), 'total': item['total']} for item in type_breakdown]
    risk_chart = [{'label': labels['risk'].get(item['risk_level'], item['risk_level']), 'total': item['total']} for item in risk_breakdown]
    parse_chart = [{'label': labels['parse'].get(item['parse_status'], item['parse_status']), 'total': item['total']} for item in parse_breakdown]
    algorithm_chart = [{'label': item['algorithm'], 'total': item['total']} for item in algorithm_breakdown]
    semantic_results_total = results.filter(algorithm__icontains='深度语义编码').count()
    relationship_graph = build_relationship_graph(list(top_results), limit=24)
    integrity_scores = compute_submission_integrity_scores(list(results[:60]), list(submissions[:60]))
    integrity_ranking = []
    for submission in submissions[:60]:
        snapshot = integrity_scores.get(submission.id)
        if snapshot:
            integrity_ranking.append({'student': submission.student.username, 'score': snapshot['score'], 'label': snapshot['label']})
    integrity_ranking.sort(key=lambda item: item['score'], reverse=True)
    course_options = _teacher_courses(request.user) if _user_role(request.user) == 'teacher' else _student_courses(request.user)
    assignment_options = assignment_queryset_for_user(request.user)
    if selected_course_id and selected_course_id.isdigit():
        assignment_options = assignment_options.filter(course_id=int(selected_course_id))

    return render(
        request,
        'checker/analytics.html',
        {
            'role': _user_role(request.user),
            'assignments_total': assignments.count(),
            'tasks_total': tasks.count(),
            'submissions_total': submissions.count(),
            'results_total': results.count(),
            'summary': summary,
            'type_breakdown': type_breakdown,
            'risk_breakdown': risk_breakdown,
            'parse_breakdown': parse_breakdown,
            'top_results': top_results,
            'type_chart': type_chart,
            'risk_chart': risk_chart,
            'parse_chart': parse_chart,
            'algorithm_chart': algorithm_chart,
            'semantic_results_total': semantic_results_total,
            'relationship_nodes': relationship_graph['nodes'],
            'relationship_edges': relationship_graph['edges'],
            'integrity_ranking': integrity_ranking[:10],
            'semantic_status': _semantic_status_for_user(request.user),
            'course_options': course_options,
            'assignment_options': assignment_options,
            'selected_course_id': selected_course_id,
            'selected_assignment_id': selected_assignment_id,
        },
    )


@login_required
def scoring_config_view(request):
    if not _teacher_required(request):
        return redirect('dashboard')
    config = get_scoring_config(request.user)
    form = ScoringConfigForm(request.POST or None, instance=config)
    if request.method == 'POST' and form.is_valid():
        scoring = form.save(commit=False)
        scoring.teacher = request.user
        scoring.save()
        messages.success(request, '智能评分权重已更新。')
        return redirect('scoring_config')
    return render(request, 'checker/form.html', {'title': '智能评分策略', 'form': form})


@login_required
def semantic_toggle(request):
    if not _teacher_required(request):
        return redirect('dashboard')
    if request.method == 'POST':
        config = get_scoring_config(request.user)
        config.semantic_enabled = not config.semantic_enabled
        config.save(update_fields=['semantic_enabled', 'updated_at'])
        messages.success(request, '深度语义增强已%s。' % ('启用' if config.semantic_enabled else '关闭'))
    return redirect(request.POST.get('next') or 'dashboard')


@login_required
def profile_center(request):
    submissions = submission_queryset_for_user(request.user)[:5]
    tasks = task_queryset_for_user(request.user)[:5]
    return render(request, 'checker/profile.html', {'role': _user_role(request.user), 'submissions': submissions, 'tasks': tasks})


@login_required
def user_list(request):
    if not _teacher_required(request):
        return redirect('dashboard')
    return render(request, 'checker/user_list.html', {'users': user_queryset()})


@login_required
def user_edit(request, user_id):
    if not _teacher_required(request):
        return redirect('dashboard')
    from django.contrib.auth.models import User
    user = get_object_or_404(User, id=user_id)
    form = UserManageForm(request.POST or None, instance=user)
    if request.method == 'POST' and form.is_valid():
        form.save()
        messages.success(request, '用户信息已更新。')
        return redirect('user_list')
    return render(request, 'checker/form.html', {'title': '编辑用户', 'form': form})


@login_required
def user_delete(request, user_id):
    if not _teacher_required(request):
        return redirect('dashboard')
    from django.contrib.auth.models import User
    user = get_object_or_404(User, id=user_id)
    if user == request.user:
        messages.error(request, '不能删除当前登录账号。')
        return redirect('user_list')
    if request.method == 'POST':
        user.delete()
        messages.success(request, '用户已删除。')
        return redirect('user_list')
    return render(request, 'checker/confirm_delete.html', {'title': '删除用户', 'object_name': user.username})
